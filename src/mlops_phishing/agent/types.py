"""Общие типы агента: контракт между циклом, инструментами, хранилищем и сервисом.

Модули агента зависят от этих типов и протоколов, а не друг от друга: цикл не знает,
чем снят скриншот, сервис не знает, как устроен цикл, а в тестах любая часть
подменяется заглушкой.

Граница доверия. Содержимое проверяемой страницы пишет атакующий, поэтому сырой HTML
и скриншот видит только изолированный аналитик страницы (PageAnalyst): у него нет
инструментов, а ответ — PageFindings со строгой схемой и короткими полями. Агент с
инструментами получает только PageFindings.
"""

from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# --- Вердикт ----------------------------------------------------------------


class Verdict(StrEnum):
    """Итог расследования. UNKNOWN — данных не хватило, а не «безопасно»."""

    PHISHING = "phishing"
    SUSPICIOUS = "suspicious"
    LEGITIMATE = "legitimate"
    UNKNOWN = "unknown"


# --- Страница ---------------------------------------------------------------


class FormInfo(BaseModel):
    """Форма на странице: куда она отправляет данные и что спрашивает."""

    action: str = Field(description="Абсолютный адрес отправки формы или пустая строка.")
    method: str = "get"
    has_password: bool = False
    input_names: list[str] = Field(default_factory=list, max_length=20)
    posts_to_other_host: bool = Field(
        default=False, description="Форма уходит на другой хост, чем сама страница."
    )


class PageSnapshot(BaseModel):
    """Снимок страницы: то, что собрал инструмент и что увидит аналитик страницы.

    Недоверенные данные целиком. В контекст агента с инструментами не попадает.
    """

    requested_url: str
    final_url: str
    status_code: int | None = None
    redirect_chain: list[str] = Field(default_factory=list)
    title: str = ""
    text_excerpt: str = Field(default="", description="Видимый текст страницы, обрезанный.")
    forms: list[FormInfo] = Field(default_factory=list)
    external_link_share: float | None = Field(
        default=None, description="Доля ссылок, ведущих на другие хосты, от 0 до 1."
    )
    # В дампы и repr не попадает: это мегабайты и недоверенное содержимое
    screenshot_png: bytes | None = Field(default=None, exclude=True, repr=False)
    error: str | None = Field(default=None, description="Почему страницу не удалось открыть.")


PageKind = Literal["login", "payment", "landing", "document", "error", "parked", "other"]
# Одно наблюдение аналитика: короткая фраза, а не пересказ страницы
ShortNote = Annotated[str, StringConstraints(max_length=120)]


class PageFindings(BaseModel):
    """Вывод изолированного аналитика страницы: единственное, что из страницы видит агент.

    Поля короткие и типизированные намеренно: длинный свободный текст был бы каналом
    для инструкций со страницы (prompt injection).
    """

    model_config = ConfigDict(extra="ignore")

    page_kind: PageKind = "other"
    brand: str | None = Field(
        default=None, max_length=60, description="Чей бренд изображает страница."
    )
    brand_matches_domain: bool | None = Field(
        default=None, description="Домен принадлежит этому бренду; null — бренда нет или неясно."
    )
    asks_credentials: bool = False
    asks_payment_data: bool = False
    suspicious_elements: list[ShortNote] = Field(default_factory=list, max_length=8)
    injection_attempt: bool = Field(
        default=False, description="На странице есть текст, адресованный ИИ или автоматике."
    )
    visual_summary: str = Field(default="", max_length=400)
    confidence: float = Field(default=0.5, ge=0, le=1)
    screenshot_used: bool = Field(default=False, description="Аналитик видел скриншот.")


class Screenshotter(Protocol):
    """Снимает скриншот страницы в изолированном браузере."""

    async def capture(self, url: str) -> bytes:
        """PNG видимой части страницы. ToolError, если страницу открыть нельзя."""
        ...


class PageAnalyst(Protocol):
    """Изолированный мультимодальный субагент: смотрит страницу, инструментов не имеет."""

    async def analyze(self, snapshot: PageSnapshot) -> PageFindings:
        """Разобрать снимок страницы. Не бросает на мусорном ответе модели: вернёт findings
        с низкой уверенностью."""
        ...


# --- Диалог -----------------------------------------------------------------


class StepRecord(BaseModel):
    """Один вызов инструмента — для показа в интерфейсе и для отчёта."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    summary: str = Field(description="Одна строка: что вернул инструмент.")
    duration_ms: float


class PendingAction(BaseModel):
    """Действие с побочным эффектом, которое ждёт подтверждения человека."""

    action_id: str
    tool: str
    arguments: dict[str, Any]
    summary: str = Field(description="Что именно будет сделано, человеческим языком.")


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AgentReply(BaseModel):
    """Ответ агента на одно сообщение пользователя."""

    session_id: str
    text: str
    steps: list[StepRecord] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    report_id: str | None = Field(default=None, description="Отчёт, сохранённый в этом ходе.")
    artifacts: list[str] = Field(
        default_factory=list, description="Имена артефактов сессии (скриншоты)."
    )
    usage: Usage = Field(default_factory=Usage)


class AgentEvent(BaseModel):
    """Событие хода агента для потоковой выдачи в интерфейс."""

    kind: Literal["thinking", "tool_start", "tool_end", "pending_action", "final"]
    data: dict[str, Any] = Field(default_factory=dict)


EventSink = Callable[[AgentEvent], Awaitable[None]]


class Agent(Protocol):
    """Расследователь: диалог с пользователем, вызовы инструментов, подтверждения."""

    async def chat(
        self,
        session_id: str,
        message: str,
        *,
        images: Sequence[bytes] = (),
        on_event: EventSink | None = None,
    ) -> AgentReply:
        """Обработать сообщение. images — картинки от пользователя (скриншот письма, SMS)."""
        ...

    async def confirm(
        self,
        session_id: str,
        action_id: str,
        approved: bool,
        *,
        on_event: EventSink | None = None,
    ) -> AgentReply:
        """Выполнить или отменить отложенное действие и продолжить ход."""
        ...

    def artifact(self, session_id: str, name: str) -> bytes | None:
        """Артефакт сессии по имени (PNG скриншота) или None."""
        ...


# --- Хранилище --------------------------------------------------------------


class BlocklistEntry(BaseModel):
    host: str
    reason: str
    added_by: str
    added_at: datetime


class HostHistory(BaseModel):
    """Что конвейер уже знает о хосте: прошлые проверки из таблицы tasks."""

    host: str
    checks: int = 0
    phishing_verdicts: int = 0
    last_probability: float | None = None
    last_checked_at: datetime | None = None


class NewReport(BaseModel):
    url: str
    host: str
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(description="Текст отчёта в Markdown.")
    evidence: list[dict[str, Any]] = Field(
        default_factory=list, description="Результаты инструментов, на которых стоит вывод."
    )


class Report(NewReport):
    report_id: str
    created_at: datetime
    has_screenshot: bool = False


class AgentStore(Protocol):
    """Память агента в Postgres: блок-лист, отчёты, история проверок хоста."""

    async def ensure_schema(self) -> None: ...

    async def host_history(self, host: str) -> HostHistory: ...

    async def blocklist_get(self, host: str) -> BlocklistEntry | None: ...

    async def blocklist_add(self, host: str, reason: str, added_by: str) -> BlocklistEntry:
        """Добавить хост. Повторное добавление обновляет причину, а не падает."""
        ...

    async def blocklist_remove(self, host: str) -> bool:
        """True, если запись была."""
        ...

    async def blocklist_list(self, limit: int = 100) -> list[BlocklistEntry]: ...

    async def save_report(self, report: NewReport, screenshot: bytes | None) -> Report: ...

    async def get_report(self, report_id: str) -> Report | None: ...

    async def report_screenshot(self, report_id: str) -> bytes | None: ...

    async def list_reports(self, limit: int = 20) -> list[Report]: ...
