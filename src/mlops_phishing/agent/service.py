"""HTTP-сервис агента: чат, поток шагов расследования, подтверждения, отчёты, блок-лист, веб-чат.

Фабрика `create_app` не знает, как собирается агент: он приходит через `open_runtime`
(в проде — `agent/main.py`, в тестах — заглушка). Сервис зависит только от протоколов
`Agent` и `AgentStore` из `types.py`.

Договорённость об исключениях (в контракте общего базового класса нет, а линтер запрещает
ловить `Exception`):
- `LookupError` — «нет такого действия / сессии» → 404;
- `RuntimeError` — сбой LLM-шлюза (недоступен, лимиты, мусорный ответ) → 502;
- `OSError`, `asyncpg.PostgresError` (`db.DEPENDENCY_ERRORS`) — база недоступна → 503.
Всё остальное — настоящая ошибка в коде: пусть станет 500 и попадёт в лог со стеком.

Аутентификации нет: это учебный стенд. Поэтому наружу отдано только перечисленное ниже,
а страница чата живёт под строгой Content-Security-Policy.
"""

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Annotated, Protocol

import structlog
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from pydantic import BaseModel, BeforeValidator, Field, field_validator
from starlette.responses import Response, StreamingResponse

from mlops_phishing import db, logging_config, telemetry
from mlops_phishing.agent.quickcheck import QuickChecker, QuickVerdict
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import normalize_host
from mlops_phishing.agent.types import (
    Agent,
    AgentEvent,
    AgentReply,
    AgentStore,
    BlocklistEntry,
    Report,
)
from mlops_phishing.config import Settings, get_settings
from mlops_phishing.metadata import get_version

log = logging.getLogger(__name__)

API_PREFIX = "/api/v1/agent"
REQUEST_ID_HEADER = "X-Request-ID"
LIVENESS_PATH = "/healthz"
STATIC_DIR = Path(str(resources.files("mlops_phishing.agent") / "static"))

# Пробы Docker: на INFO засоряли бы лог и трейсы
TRACE_EXCLUDED_URLS = LIVENESS_PATH.lstrip("/") + "$"

# Пока модель думает, а инструмент молчит, соединение держим живым: прокси режут тишину
KEEPALIVE_SECONDS = 15.0

MAX_IMAGES = 3
MAX_IMAGE_BYTES = 4 * 1024 * 1024
# base64 длиннее исходных байт на треть: слишком длинную строку отбрасываем до декодирования
MAX_IMAGE_BASE64_CHARS = MAX_IMAGE_BYTES * 4 // 3 + 8

# session_id попадает в лог, в путь артефакта и в память агента: только безопасные символы
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)
# Буквы любого алфавита: у фишинга на похожих буквах хост нелатинский (IDN)
ARTIFACT_NAME_RE = re.compile(r"^screenshot:[\w.:-]{1,253}$")
REPORT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

LLM_UNAVAILABLE = "LLM-шлюз недоступен, попробуйте позже."
STORAGE_UNAVAILABLE = "Хранилище агента недоступно, попробуйте позже."
UNKNOWN_ACTION = "Действие не найдено: оно уже выполнено, отменено или сессия сброшена."

CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)


class Runtime(Protocol):
    """Всё, что нужно сервису от собранного агента."""

    agent: Agent
    store: AgentStore
    quick: QuickChecker

    async def aclose(self) -> None: ...


OpenRuntime = Callable[[Settings], Awaitable[Runtime]]


# --- Картинки -----------------------------------------------------------------


def sniff_image(data: bytes) -> bool:
    """PNG, JPEG или WebP по сигнатуре байтов: заголовку Content-Type верить нельзя."""
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def decode_image(raw: object) -> bytes:
    """Декодировать base64-картинку (допустим префикс data:), проверить размер и тип."""
    if not isinstance(raw, str):
        raise ValueError("картинка должна быть строкой base64")
    payload = raw.split(",", 1)[1] if raw.startswith("data:") and "," in raw else raw
    if len(payload) > MAX_IMAGE_BASE64_CHARS:
        raise ValueError(f"картинка больше {MAX_IMAGE_BYTES // (1024 * 1024)} МБ")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("картинка не является корректным base64") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"картинка больше {MAX_IMAGE_BYTES // (1024 * 1024)} МБ")
    if not sniff_image(data):
        raise ValueError("поддерживаются только PNG, JPEG и WebP")
    return data


ImageBytes = Annotated[bytes, BeforeValidator(decode_image)]


# --- Модели запросов ----------------------------------------------------------


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=4000)
    images: list[ImageBytes] = Field(default_factory=list, max_length=MAX_IMAGES)


class ConfirmRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    action_id: str = Field(min_length=1, max_length=64)
    approved: bool


class QuickCheckRequest(BaseModel):
    # Те же правила, что у POST /api/v1/tasks: схема http(s), без пробелов и управляющих символов
    url: str = Field(min_length=1, max_length=2048, pattern=r"(?i)^https?://[^\s\x00-\x1f\x7f]+$")

    @field_validator("url")
    @classmethod
    def has_valid_host(cls, value: str) -> str:
        try:
            normalize_host(value)
        except ToolError as exc:
            raise ValueError(str(exc)) from exc
        return value


# --- Ошибки зависимостей ------------------------------------------------------


def classify(exc: BaseException) -> tuple[int, str] | None:
    """Ожидаемая ошибка → (HTTP-статус, текст пользователю); None — это баг, пусть будет 500."""
    if isinstance(exc, LookupError):
        return 404, UNKNOWN_ACTION
    if isinstance(exc, RuntimeError):
        return 502, LLM_UNAVAILABLE
    if isinstance(exc, db.DEPENDENCY_ERRORS):
        return 503, STORAGE_UNAVAILABLE
    return None


EXPECTED_ERRORS = (LookupError, RuntimeError, *db.DEPENDENCY_ERRORS)


def log_failure(request: Request | None, exc: BaseException, status: int) -> None:
    """Подробности сбоя — только в лог: пользователю уходит короткий дружелюбный текст."""
    where = f"{request.method} {request.url.path}" if request else "stream"
    log.warning("%s -> %d: %s: %s", where, status, type(exc).__name__, exc, exc_info=status >= 500)


async def handle_dependency_error(request: Request, exc: Exception) -> JSONResponse:
    problem = classify(exc)
    status, detail = problem if problem else (500, "Внутренняя ошибка.")
    log_failure(request, exc, status)
    return JSONResponse({"detail": detail}, status_code=status)


# --- Зависимости эндпоинтов ---------------------------------------------------


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


RuntimeDep = Annotated[Runtime, Depends(get_runtime)]


# --- Поток событий ------------------------------------------------------------


def sse(event: str, data: str) -> str:
    """Одно SSE-событие. data — одна строка JSON, поэтому переносов внутри нет."""
    return f"event: {event}\ndata: {data}\n\n"


def sse_error(status: int, message: str) -> str:
    return sse("error", json.dumps({"status": status, "message": message}, ensure_ascii=False))


async def event_stream(
    run: Callable[[Callable[[AgentEvent], Awaitable[None]]], Awaitable[AgentReply]],
) -> AsyncGenerator[str]:
    """События агента по мере появления, затем `reply` или `error`.

    Агент работает в отдельной задаче и кладёт события в очередь: так поток можно
    прервать (клиент закрыл вкладку) и отменить расследование, не дожидаясь конца.
    """
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    async def sink(event: AgentEvent) -> None:
        await queue.put(event)

    async def work() -> AgentReply:
        try:
            return await run(sink)
        finally:
            await queue.put(None)

    task = asyncio.create_task(work())
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if event is None:
                break
            yield sse(event.kind, json.dumps(event.data, ensure_ascii=False, default=str))
        try:
            reply = task.result()
        except EXPECTED_ERRORS as exc:
            problem = classify(exc) or (500, "Внутренняя ошибка.")
            log_failure(None, exc, problem[0])
            yield sse_error(*problem)
        else:
            yield sse("reply", reply.model_dump_json())
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


# --- Маршруты -----------------------------------------------------------------

router = APIRouter(prefix=API_PREFIX, tags=["agent"])


@router.post("/chat", summary="Сообщение агенту")
async def chat(body: ChatRequest, runtime: RuntimeDep) -> AgentReply:
    session_id = body.session_id or uuid.uuid4().hex
    return await runtime.agent.chat(session_id, body.message, images=body.images)


@router.post("/chat/stream", summary="Сообщение агенту с потоком шагов (SSE)")
async def chat_stream(body: ChatRequest, runtime: RuntimeDep) -> StreamingResponse:
    session_id = body.session_id or uuid.uuid4().hex

    def run(sink: Callable[[AgentEvent], Awaitable[None]]) -> Awaitable[AgentReply]:
        return runtime.agent.chat(session_id, body.message, images=body.images, on_event=sink)

    return StreamingResponse(
        event_stream(run),
        media_type="text/event-stream",
        # no-transform и X-Accel-Buffering: прокси не должны копить поток до конца ответа
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/confirm", summary="Подтвердить или отклонить отложенное действие")
async def confirm(body: ConfirmRequest, runtime: RuntimeDep) -> AgentReply:
    try:
        return await runtime.agent.confirm(body.session_id, body.action_id, body.approved)
    except LookupError as exc:
        log_failure(None, exc, 404)
        raise HTTPException(status_code=404, detail=UNKNOWN_ACTION) from exc


@router.get(
    "/sessions/{session_id}/artifacts/{name}",
    summary="Артефакт сессии (скриншот)",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def session_artifact(session_id: str, name: str, runtime: RuntimeDep) -> Response:
    if not SESSION_ID_RE.match(session_id) or not ARTIFACT_NAME_RE.match(name):
        raise HTTPException(status_code=404, detail="Артефакт не найден.")
    data = runtime.agent.artifact(session_id, name)
    if data is None:
        raise HTTPException(status_code=404, detail="Артефакт не найден.")
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@router.post("/quick-check", summary="Быстрая проверка адреса для расширения (без LLM)")
async def quick_check(body: QuickCheckRequest, runtime: RuntimeDep) -> QuickVerdict:
    return await runtime.quick.check(body.url)


@router.get("/reports", summary="Последние отчёты")
async def list_reports(
    runtime: RuntimeDep, limit: Annotated[int, Query(ge=1, le=100)] = 20
) -> list[Report]:
    return await runtime.store.list_reports(limit)


@router.get("/reports/{report_id}", summary="Отчёт")
async def get_report(report_id: str, runtime: RuntimeDep) -> Report:
    report = await runtime.store.get_report(report_id) if REPORT_ID_RE.match(report_id) else None
    if report is None:
        raise HTTPException(status_code=404, detail="Отчёт не найден.")
    return report


@router.get(
    "/reports/{report_id}/screenshot.png",
    summary="Скриншот из отчёта",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def report_screenshot(report_id: str, runtime: RuntimeDep) -> Response:
    data = (
        await runtime.store.report_screenshot(report_id) if REPORT_ID_RE.match(report_id) else None
    )
    if data is None:
        raise HTTPException(status_code=404, detail="Скриншот не найден.")
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@router.get("/blocklist", summary="Блок-лист")
async def blocklist(
    runtime: RuntimeDep, limit: Annotated[int, Query(ge=1, le=500)] = 100
) -> list[BlocklistEntry]:
    return await runtime.store.blocklist_list(limit)


# --- Сборка приложения --------------------------------------------------------


def access_log_level(path: str, status_code: int) -> int:
    """Уровень записи о запросе: проблемы заметны, успешные пробы — на DEBUG."""
    if status_code >= 500:
        return logging.ERROR
    if status_code >= 400:
        return logging.WARNING
    return logging.DEBUG if path == LIVENESS_PATH else logging.INFO


def create_app(open_runtime: OpenRuntime) -> FastAPI:
    """Собрать приложение; сборку агента (`Runtime`) выполняет переданная функция."""
    settings = get_settings()
    # При импорте, а не в lifespan: строки uvicorn о старте идут раньше lifespan
    logging_config.setup_logging(settings.log_level, "agent", settings.environment)
    tracing = telemetry.setup_telemetry("agent", instrument_asyncpg=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.runtime = await open_runtime(settings)
        log.info("Агент %s запущен (environment=%s)", get_version(), settings.environment)
        try:
            yield
        finally:
            log.info("Остановка агента: закрываем браузер, клиент LLM и пул базы")
            await app.state.runtime.aclose()
            log.info("Агент остановлен")
            # Последним: спаны остановки тоже должны уйти в Collector
            tracing.shutdown()

    app = FastAPI(
        title="Аналитик фишинга",
        version=get_version(),
        description="ИИ-агент: расследует URL инструментами и выполняет действия с подтверждением.",
        lifespan=lifespan,
        # Стенд без аутентификации: схема и Swagger не входят в перечень публикуемого
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Request-id в логи запроса, строка access-лога и защитные заголовки."""
        request_id = uuid.uuid4().hex[:8]
        started_at = time.perf_counter()
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            response = await call_next(request)
            log.log(
                access_log_level(request.url.path, response.status_code),
                "%s %s -> %d",
                request.method,
                request.url.path,
                response.status_code,
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round((time.perf_counter() - started_at) * 1000, 1),
                },
            )
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    # Базу и шлюз проверяют не в каждом обработчике, а одним местом
    for error_type in (RuntimeError, *db.DEPENDENCY_ERRORS):
        app.add_exception_handler(error_type, handle_dependency_error)

    @app.get(LIVENESS_PATH, summary="Liveness-проверка", tags=["system"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.telemetry = tracing
    FastAPIInstrumentor.instrument_app(
        app, excluded_urls=TRACE_EXCLUDED_URLS, exclude_spans=["receive", "send"]
    )
    return app
