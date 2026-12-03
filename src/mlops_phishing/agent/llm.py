"""Клиент LLM: один интерфейс `ChatModel` и реализация поверх OpenAI-совместимого шлюза.

Остальной код агента не знает про SDK: он зависит от `ChatModel` и `Completion`, поэтому
в тестах модель заменяется скриптованной заглушкой.

Шлюз — LiteLLM поверх llama.cpp, модель Qwen-семейства: текст, картинки (image_url с
data URI) и tool calling. Ключ шлюза ограничен: 2 параллельных запроса, 20 запросов и
100 тысяч токенов в минуту. Параллелизм держит семафор, повторы на 429/5xx делает сам SDK.

Поддержка `response_format` с JSON-схемой на шлюзе не проверена, поэтому структурные
ответы (аналитик страницы, чтение картинок) просим в промпте и разбираем сами: `ask_json`.

Тексты промптов и ответов не попадают ни в спаны, ни в логи: они большие и частично
недоверенные (содержимое чужих страниц).
"""

import asyncio
import base64
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from mlops_phishing import telemetry
from mlops_phishing.agent.metrics import (
    CallOutcome,
    Purpose,
    llm_duration,
    llm_requests,
    llm_tokens,
)
from mlops_phishing.config import Settings

log = logging.getLogger(__name__)

Message = dict[str, Any]

# Повторы на 429/5xx и сетевые сбои делает SDK с экспоненциальной паузой
MAX_RETRIES = 3
# «Размышления» Qwen на шлюзе отключаем: ответ в разы быстрее, а лимит ключа — 20 запросов
# в минуту. Параметр уходит в chat template llama.cpp и другим шлюзам безвреден
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
# Столько раз просим модель дать валидный JSON
JSON_ATTEMPTS = 2
# Сколько символов битого ответа возвращаем модели при просьбе исправиться
BAD_ANSWER_ECHO = 1000


class LLMError(RuntimeError):
    """Шлюз LLM не ответил. Текст короткий: без ключа, без тела запроса и ответа."""


class LLMNotConfiguredError(RuntimeError):
    """Не задан ключ шлюза: агент не стартует, а не падает на первом запросе."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    # Сырая JSON-строка от модели: разбирает и проверяет реестр инструментов
    arguments: str


@dataclass(frozen=True)
class Completion:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatModel(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        purpose: str,
    ) -> Completion:
        """Один запрос к модели. purpose — Purpose: кто спрашивает (для метрик и спанов)."""
        ...


class OpenAIChatModel:
    """ChatModel поверх AsyncOpenAI."""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        api_key = settings.llm_api_key.get_secret_value()
        if not api_key:
            raise LLMNotConfiguredError("Не задан LLM_API_KEY: ключ шлюза LLM берётся из окружения")
        self._model = settings.llm_model
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=api_key,
            timeout=settings.llm_timeout,
            max_retries=MAX_RETRIES,
        )
        self._slots = asyncio.Semaphore(settings.llm_max_concurrency)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        purpose: str,
    ) -> Completion:
        # Спан и таймер внутри семафора: ожидание места в лимите ключа не время шлюза
        async with self._slots:
            attributes = {"gen_ai.request.model": self._model, "llm.purpose": purpose}
            with telemetry.tracer().start_as_current_span(
                "llm.chat", attributes=attributes
            ) as span:
                completion = await self._timed_request(messages, tools, purpose)
                span.set_attribute("gen_ai.usage.input_tokens", completion.prompt_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", completion.completion_tokens)
        llm_tokens.add(completion.prompt_tokens, {"direction": "input"})
        llm_tokens.add(completion.completion_tokens, {"direction": "output"})
        return completion

    async def _timed_request(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None,
        purpose: str,
    ) -> Completion:
        started = time.perf_counter()
        outcome = CallOutcome.ERROR
        try:
            completion = await self._request(messages, tools)
            outcome = CallOutcome.OK
        finally:
            # Исключение само станет статусом ERROR и событием на спане llm.chat
            llm_requests.add(1, {"purpose": purpose, "outcome": outcome})
            llm_duration.record(time.perf_counter() - started, {"purpose": purpose})
        return completion

    async def _request(
        self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]] | None
    ) -> Completion:
        params: dict[str, Any] = {"extra_body": NO_THINKING}
        if tools:
            params["tools"] = list(tools)
        try:
            response = await self._client.chat.completions.create(
                model=self._model, messages=list(messages), **params
            )
        except openai.APITimeoutError as exc:
            raise LLMError("Шлюз LLM не ответил за отведённое время") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"Шлюз LLM вернул ошибку {exc.status_code}") from exc
        except openai.OpenAIError as exc:
            raise LLMError("Шлюз LLM недоступен") from exc
        if not response.choices:
            raise LLMError("Шлюз LLM вернул пустой ответ")
        message = response.choices[0].message
        calls = [
            ToolCall(call.id, call.function.name, call.function.arguments or "")
            for call in message.tool_calls or []
            if call.type == "function"
        ]
        usage = response.usage
        return Completion(
            text=message.content or "",
            tool_calls=calls,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


def image_part(data: bytes, mime: str) -> dict[str, Any]:
    """Часть сообщения с картинкой: шлюз принимает её как image_url с data URI."""
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


# --- Структурные ответы ------------------------------------------------------


def find_json_object(text: str) -> dict[str, Any]:
    """Первый JSON-объект в тексте: модель может обернуть его в ```json или пояснения."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    raise ValueError("в ответе нет JSON-объекта")


def _limits(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Ограничения поля из JSON-схемы; у `str | None` они лежат внутри anyOf."""
    merged = dict(spec)
    for variant in spec.get("anyOf", []):
        merged = {**variant, **merged}
    return merged


def clip_to_schema(model: type[BaseModel], data: dict[str, Any]) -> dict[str, Any]:
    """Обрезать строки и списки до лимитов схемы (maxLength, maxItems): модель любит писать лишнее.

    Лучше потерять хвост, чем весь ответ: валидация иначе отвергла бы его целиком.
    """
    clipped = dict(data)
    for name, spec in model.model_json_schema().get("properties", {}).items():
        value = clipped.get(name)
        limits = _limits(spec)
        if isinstance(value, str) and "maxLength" in limits:
            clipped[name] = value[: limits["maxLength"]]
        elif isinstance(value, list):
            # У списка два лимита: число элементов и длина каждого строкового элемента
            item_limit = spec.get("items", {}).get("maxLength")
            items = value[: limits.get("maxItems", len(value))]
            clipped[name] = [
                item[:item_limit] if item_limit and isinstance(item, str) else item
                for item in items
            ]
    return clipped


def parse_model[T: BaseModel](text: str, model: type[T]) -> T:
    """Разобрать ответ модели в pydantic-модель. ValueError (и ValidationError) — не вышло."""
    return model.model_validate(clip_to_schema(model, find_json_object(text)))


def describe_problem(exc: ValueError) -> str:
    """Что не так с ответом — для просьбы исправиться, без значений полей."""
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
    return str(exc)


async def ask_json[T: BaseModel](
    chat_model: ChatModel, messages: Sequence[Message], model: type[T], *, purpose: Purpose
) -> T | None:
    """Попросить у модели JSON и разобрать его; один повтор с описанием ошибки.

    None — модель дважды ответила мусором. LLMError пробрасывается: решает вызывающий.
    """
    dialog = list(messages)
    for attempt in range(JSON_ATTEMPTS):
        completion = await chat_model.complete(dialog, purpose=purpose)
        try:
            return parse_model(completion.text, model)
        except ValueError as exc:
            log.warning("Ответ модели не разобран", extra={"purpose": purpose, "attempt": attempt})
            dialog += [
                {"role": "assistant", "content": completion.text[:BAD_ANSWER_ECHO]},
                {
                    "role": "user",
                    "content": f"Ответ не принят: {describe_problem(exc)}. "
                    "Верни только один JSON-объект по схеме, без пояснений.",
                },
            ]
    return None
