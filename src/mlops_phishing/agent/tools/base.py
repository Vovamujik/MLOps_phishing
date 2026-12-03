"""Инструмент агента и реестр инструментов.

Инструмент — это имя, описание для модели, схема аргументов (pydantic) и async-обработчик.
Аргументы пишет модель, поэтому это внешний ввод: реестр проверяет их схемой до вызова
обработчика, а ошибку возвращает модели текстом — она может исправиться и повторить.

Действия с побочным эффектом помечены requires_confirmation. Реестр их не исполняет сам
по себе: решение о подтверждении принимает цикл агента (спрашивает человека), а не модель.
"""

import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

# Что показываем модели, когда инструмент упал неожиданно: без деталей исключения,
# в них могут быть адреса и данные внутренних сервисов
INTERNAL_ERROR = "Инструмент завершился с внутренней ошибкой, результата нет."


class ToolError(Exception):
    """Ожидаемая ошибка инструмента. Текст увидит модель: без секретов и стектрейсов."""


@dataclass(frozen=True)
class EvidenceItem:
    """Результат одного вызова — доказательная база отчёта."""

    tool: str
    arguments: dict[str, Any]
    content: dict[str, Any]


@dataclass
class ToolContext:
    """Состояние сессии, доступное обработчикам.

    artifacts — бинарные результаты (скриншоты) по имени: модели с инструментами они не
    отправляются, их отдаёт интерфейс и прикладывает отчёт. evidence дописывает цикл
    агента после каждого успешного вызова.
    """

    session_id: str
    artifacts: dict[str, bytes] = field(default_factory=dict)
    evidence: list[EvidenceItem] = field(default_factory=list)


@dataclass(frozen=True)
class ToolResult:
    """Что вернул инструмент.

    content уходит модели (JSON), summary — одна строка для интерфейса и лога,
    artifacts складываются в ToolContext.artifacts.
    """

    content: dict[str, Any]
    ok: bool = True
    summary: str = ""
    artifacts: dict[str, bytes] = field(default_factory=dict)


Handler = Callable[[Any, ToolContext], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Tool:
    """Описание инструмента для модели и его обработчик."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    requires_confirmation: bool = False
    # Текст вопроса человеку: что именно будет сделано. Нужен действиям с подтверждением
    describe_action: Callable[[Any], str] | None = None

    def openai_schema(self) -> dict[str, Any]:
        """Описание в формате tools Chat Completions."""
        parameters = self.args_model.model_json_schema()
        # Заголовки pydantic модели только шумят в промпте
        parameters.pop("title", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def action_summary(self, args: BaseModel) -> str:
        if self.describe_action is not None:
            return self.describe_action(args)
        return f"{self.name}({args.model_dump_json()})"


class ToolRegistry:
    """Набор инструментов агента: схемы для модели, проверка аргументов, вызов."""

    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Инструмент {tool.name} зарегистрирован дважды")
            self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self._tools.values()]

    def parse_arguments(self, name: str, raw: str) -> BaseModel:
        """Разобрать аргументы от модели. ToolError — нет инструмента или аргументы не те."""
        tool = self._tools.get(name)
        if tool is None:
            known = ", ".join(self._tools)
            raise ToolError(f"Инструмента {name} нет. Доступны: {known}")
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise ToolError(f"Аргументы {name} — не JSON: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise ToolError(f"Аргументы {name} должны быть JSON-объектом")
        try:
            return tool.args_model.model_validate(payload)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'аргументы'}: {error['msg']}"
                for error in exc.errors()
            )
            raise ToolError(f"Неверные аргументы {name}: {problems}") from exc

    async def call(self, name: str, args: BaseModel, ctx: ToolContext) -> ToolResult:
        """Вызвать инструмент. Не бросает: ошибка становится результатом с ok=False."""
        tool = self._tools.get(name)
        if tool is None:
            return failure(f"Инструмента {name} нет")
        try:
            result = await tool.handler(args, ctx)
        except ToolError as exc:
            return failure(str(exc))
        # Граница: любой сбой инструмента не роняет ход агента
        except Exception:
            log.exception("Инструмент %s упал", name, extra={"tool": name})
            return failure(INTERNAL_ERROR)
        ctx.artifacts.update(result.artifacts)
        return result


def failure(message: str) -> ToolResult:
    """Результат-ошибка в едином виде: модель видит поле error."""
    return ToolResult(content={"error": message}, ok=False, summary=message)
