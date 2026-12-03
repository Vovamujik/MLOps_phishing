"""Метрики агента: сколько запросов к LLM, сколько они длятся и тратят, чем кончаются ходы.

Инструменты создаются на глобальном meter, как в instruments.py: пока провайдер не
настроен, это прокси, после setup_telemetry они пишут в настоящий. Лейблы только низкой
кардинальности (purpose, outcome, tool, direction): session_id, URL и хосты остаются в
логах и трейсах, в метриках каждый из них стал бы отдельным рядом.
"""

from enum import StrEnum

from opentelemetry import metrics

from mlops_phishing.metadata import get_version

_meter = metrics.get_meter("mlops_phishing", get_version())


class Purpose(StrEnum):
    """Кто обращается к LLM."""

    INVESTIGATOR = "investigator"
    PAGE_ANALYST = "page_analyst"
    INTAKE = "intake"


class CallOutcome(StrEnum):
    OK = "ok"
    ERROR = "error"


class ToolOutcome(StrEnum):
    """declined — человек отклонил действие или отменил его новым сообщением."""

    OK = "ok"
    ERROR = "error"
    DECLINED = "declined"


class TurnOutcome(StrEnum):
    """answered — финальный ответ, pending — ждём подтверждения, max_steps — упёрлись в потолок."""

    ANSWERED = "answered"
    PENDING = "pending"
    MAX_STEPS = "max_steps"
    ERROR = "error"


llm_requests = _meter.create_counter(
    "agent.llm.requests", unit="{request}", description="Запросов к LLM по purpose и outcome."
)
llm_duration = _meter.create_histogram(
    "agent.llm.duration", unit="s", description="Время одного запроса к LLM."
)
llm_tokens = _meter.create_counter(
    "agent.llm.tokens", unit="{token}", description="Токены LLM по direction (input|output)."
)
tool_calls = _meter.create_counter(
    "agent.tool.calls", unit="{call}", description="Вызовов инструментов по tool и outcome."
)
tool_duration = _meter.create_histogram(
    "agent.tool.duration", unit="s", description="Время выполнения инструмента."
)
turns = _meter.create_counter("agent.turns", unit="{turn}", description="Ходов агента по исходу.")
quick_checks = _meter.create_counter(
    "agent.quick_checks",
    unit="{check}",
    description="Быстрых проверок расширения по уровню (ok|suspicious|blocked|unknown).",
)
