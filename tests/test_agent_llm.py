"""Клиент LLM: запрос к шлюзу, ошибки, лимит параллелизма, телеметрия и разбор JSON."""

import asyncio
import json
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, SecretStr

from mlops_phishing.agent.llm import (
    NO_THINKING,
    LLMError,
    LLMNotConfiguredError,
    OpenAIChatModel,
    ask_json,
    clip_to_schema,
    find_json_object,
    image_part,
    parse_model,
)
from mlops_phishing.agent.metrics import Purpose
from mlops_phishing.config import Settings

from .agent_fakes import ScriptedModel, reply
from .conftest import histogram_count, metric_value, span_named

GATEWAY_KEY = "sk-very-secret-key"


def completion_json(content: str = "привет", *, tool_calls: list[dict[str, Any]] | None = None):
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "bonsai2-27b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def make_model(handler, **overrides: Any) -> OpenAIChatModel:
    """Клиент настоящего SDK, но вместо сети — обработчик запросов."""
    settings = Settings(llm_api_key=SecretStr(GATEWAY_KEY), **overrides)
    client = AsyncOpenAI(
        base_url="http://gateway.test/v1",
        api_key=GATEWAY_KEY,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIChatModel(settings, client)


def ok_handler(sent: list[dict[str, Any]]):
    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=completion_json())

    return handler


async def test_complete_returns_text_and_usage_and_disables_thinking() -> None:
    sent: list[dict[str, Any]] = []
    model = make_model(ok_handler(sent))

    result = await model.complete([{"role": "user", "content": "hi"}], purpose="intake")

    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("привет", 7, 3)
    assert result.tool_calls == []
    body = sent[0]
    assert body["model"] == "bonsai2-27b"
    assert body["chat_template_kwargs"] == NO_THINKING["chat_template_kwargs"]
    assert "tools" not in body


async def test_complete_passes_tools_and_returns_raw_tool_arguments() -> None:
    calls = [
        {"id": "c1", "type": "function", "function": {"name": "score_url", "arguments": "{bad"}}
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["tools"] == [{"type": "function"}]
        return httpx2.Response(200, json=completion_json("", tool_calls=calls))

    result = await make_model(handler).complete(
        [{"role": "user", "content": "x"}], tools=[{"type": "function"}], purpose="investigator"
    )

    [call] = result.tool_calls
    # Аргументы не разбираем: это работа реестра инструментов
    assert (call.id, call.name, call.arguments) == ("c1", "score_url", "{bad")


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(500, json={"error": {"message": f"boom {GATEWAY_KEY} body"}}),
        httpx2.Response(429, json={"error": {"message": "rate limit"}}),
    ],
)
async def test_gateway_status_error_becomes_llm_error_without_secrets(response) -> None:
    model = make_model(lambda request: response)

    with pytest.raises(LLMError) as raised:
        await model.complete([{"role": "user", "content": "private prompt"}], purpose="intake")

    text = str(raised.value)
    assert str(response.status_code) in text
    assert GATEWAY_KEY not in text
    assert "private prompt" not in text
    assert "boom" not in text


async def test_timeout_and_connection_errors_become_llm_error() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="не ответил"):
        await make_model(timeout).complete([], purpose="intake")
    with pytest.raises(LLMError, match="недоступен"):
        await make_model(refused).complete([], purpose="intake")


async def test_empty_choices_is_llm_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={**completion_json(), "choices": []})

    with pytest.raises(LLMError, match="пустой"):
        await make_model(handler).complete([], purpose="intake")


def test_empty_api_key_fails_at_creation() -> None:
    with pytest.raises(LLMNotConfiguredError, match="LLM_API_KEY"):
        OpenAIChatModel(Settings(llm_api_key=SecretStr("")))


def test_real_client_is_built_from_settings() -> None:
    model = OpenAIChatModel(Settings(llm_api_key=SecretStr(GATEWAY_KEY)))

    assert model._client.max_retries == 3


async def test_concurrency_is_limited_by_settings() -> None:
    running = peak = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return httpx2.Response(200, json=completion_json())

    model = make_model(handler, llm_max_concurrency=2)

    await asyncio.gather(*(model.complete([], purpose="intake") for _ in range(6)))

    assert peak == 2


async def test_span_and_metrics_without_prompt_text(spans) -> None:
    ok_before = metric_value("agent.llm.requests", purpose="page_analyst", outcome="ok")
    in_before = metric_value("agent.llm.tokens", direction="input")
    count_before = histogram_count("agent.llm.duration", purpose="page_analyst")

    await make_model(ok_handler([])).complete(
        [{"role": "user", "content": "СЕКРЕТНЫЙ ПРОМПТ"}], purpose="page_analyst"
    )

    span = span_named(spans, "llm.chat")
    assert dict(span.attributes) == {
        "gen_ai.request.model": "bonsai2-27b",
        "llm.purpose": "page_analyst",
        "gen_ai.usage.input_tokens": 7,
        "gen_ai.usage.output_tokens": 3,
    }
    assert "СЕКРЕТНЫЙ ПРОМПТ" not in str(span.attributes)
    assert metric_value("agent.llm.requests", purpose="page_analyst", outcome="ok") == ok_before + 1
    assert metric_value("agent.llm.tokens", direction="input") == in_before + 7
    assert histogram_count("agent.llm.duration", purpose="page_analyst") == count_before + 1


async def test_failed_request_marks_span_error(spans) -> None:
    before = metric_value("agent.llm.requests", purpose="intake", outcome="error")
    model = make_model(lambda request: httpx2.Response(503, json={}))

    with pytest.raises(LLMError):
        await model.complete([], purpose="intake")

    span = span_named(spans, "llm.chat")
    assert span.status.status_code.name == "ERROR"
    assert any(event.name == "exception" for event in span.events)
    assert metric_value("agent.llm.requests", purpose="intake", outcome="error") == before + 1


def test_image_part_is_data_uri() -> None:
    part = image_part(b"abc", "image/png")

    assert part == {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}


# --- Разбор JSON -------------------------------------------------------------


class Sample(BaseModel):
    name: str = Field(max_length=5)
    brand: str | None = Field(default=None, max_length=3)
    tags: list[str] = Field(default_factory=list, max_length=2)
    notes: list[str] = Field(default_factory=list, max_length=3)
    score: float = Field(default=0.5, ge=0, le=1)


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "ok"}',
        'Вот ответ:\n```json\n{"name": "ok"}\n```',
        'мусор {не json} и {"name": "ok"} хвост',
        '["список"] {"name": "ok"}',
    ],
)
def test_find_json_object_handles_fences_and_noise(text: str) -> None:
    assert find_json_object(text) == {"name": "ok"}


@pytest.mark.parametrize("text", ["", "нет объекта", "[1, 2]", "{незакрытый"])
def test_find_json_object_rejects_text_without_object(text: str) -> None:
    with pytest.raises(ValueError, match="нет JSON-объекта"):
        find_json_object(text)


def test_parse_model_clips_long_fields_instead_of_failing() -> None:
    text = json.dumps(
        {"name": "abcdefghij", "brand": "xxxxxx", "tags": ["a", "b", "c"], "notes": ["12345", "z"]}
    )

    parsed = parse_model(text, Sample)

    assert parsed.name == "abcde"
    assert parsed.brand == "xxx"
    assert parsed.tags == ["a", "b"]


def test_clip_to_schema_clips_lists_and_keeps_other_values() -> None:
    class Items(BaseModel):
        urls: list[str] = Field(max_length=2)

    clipped = clip_to_schema(Items, {"urls": ["a", "b", "c"], "extra": 1})

    assert clipped == {"urls": ["a", "b"], "extra": 1}


def test_parse_model_still_rejects_wrong_types() -> None:
    with pytest.raises(ValueError, match="score"):
        parse_model('{"name": "ok", "score": 7}', Sample)


async def test_ask_json_retries_once_with_error_description() -> None:
    model = ScriptedModel(reply("не json"), reply('{"name": "ok"}'))

    result = await ask_json(
        model, [{"role": "user", "content": "q"}], Sample, purpose=Purpose.INTAKE
    )

    assert result == Sample(name="ok")
    retry = model.requests[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": "не json"}
    assert "нет JSON-объекта" in retry[-1]["content"]
    assert [r["purpose"] for r in model.requests] == ["intake", "intake"]


async def test_ask_json_gives_up_after_two_bad_answers() -> None:
    model = ScriptedModel(reply("мусор"), reply('{"score": 9}'))

    result = await ask_json(model, [], Sample, purpose=Purpose.INTAKE)

    assert result is None


async def test_ask_json_propagates_gateway_errors() -> None:
    model = ScriptedModel(LLMError("шлюз лёг"))

    with pytest.raises(LLMError):
        await ask_json(model, [], Sample, purpose=Purpose.INTAKE)


def test_clip_to_schema_clips_every_item_of_a_string_list() -> None:
    # Длинные элементы списка были бы каналом для текста со страницы в обход схемы
    from mlops_phishing.agent.types import PageFindings

    findings = parse_model(
        json.dumps({"suspicious_elements": ["x" * 5000] * 20, "page_kind": "login"}), PageFindings
    )

    assert len(findings.suspicious_elements) == 8
    assert {len(item) for item in findings.suspicious_elements} == {120}
