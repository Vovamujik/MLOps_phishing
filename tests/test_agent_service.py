"""Тесты HTTP-сервиса агента на подставных Agent и AgentStore.

Агент и хранилище подменяются заглушками через `create_app(open_runtime)`: сервис не знает,
как собирается настоящий агент, и тесты тоже не должны.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from mlops_phishing.agent import service
from mlops_phishing.agent.quickcheck import Level, Popularity, QuickVerdict
from mlops_phishing.agent.types import (
    AgentEvent,
    AgentReply,
    BlocklistEntry,
    EventSink,
    NewReport,
    PendingAction,
    Report,
    StepRecord,
    Verdict,
)
from mlops_phishing.config import get_settings

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16
API = "/api/v1/agent"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


STEP = StepRecord(
    tool="ml_score", arguments={"url": "http://x.test"}, ok=True, summary="p=0.97", duration_ms=12
)


class FakeAgent:
    """Агент-заглушка: запоминает вызовы, шлёт заданные события, бросает заданную ошибку."""

    def __init__(self) -> None:
        self.chats: list[tuple[str, str, list[bytes]]] = []
        self.confirms: list[tuple[str, str, bool]] = []
        self.error: BaseException | None = None
        self.delay = 0.0
        self.pending: PendingAction | None = None
        self.cancelled = False

    def reply(self, session_id: str, text: str = "Готово") -> AgentReply:
        return AgentReply(
            session_id=session_id,
            text=text,
            steps=[STEP],
            pending_action=self.pending,
            report_id="r1",
            artifacts=["screenshot:x.test"],
        )

    async def chat(
        self,
        session_id: str,
        message: str,
        *,
        images: Sequence[bytes] = (),
        on_event: EventSink | None = None,
    ) -> AgentReply:
        self.chats.append((session_id, message, list(images)))
        if on_event:
            await on_event(AgentEvent(kind="thinking"))
            await on_event(AgentEvent(kind="tool_start", data={"tool": "ml_score"}))
            await on_event(AgentEvent(kind="tool_end", data=STEP.model_dump()))
            await on_event(AgentEvent(kind="final", data={"text": "Готово"}))
        if self.delay:
            try:
                await asyncio.sleep(self.delay)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if self.error:
            raise self.error
        return self.reply(session_id)

    async def confirm(
        self, session_id: str, action_id: str, approved: bool, *, on_event: EventSink | None = None
    ) -> AgentReply:
        self.confirms.append((session_id, action_id, approved))
        if self.error:
            raise self.error
        return self.reply(session_id, "Выполнено" if approved else "Отменено")

    def artifact(self, session_id: str, name: str) -> bytes | None:
        names = ("screenshot:x.test", "screenshot:пример.рф")
        return PNG if session_id == "s1" and name in names else None


def make_report(report_id: str = "r1", *, shot: bool = True) -> Report:
    return Report(
        report_id=report_id,
        created_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
        url="http://x.test/login",
        host="x.test",
        verdict=Verdict.PHISHING,
        confidence=0.93,
        summary="## Итог\n**Фишинг**",
        evidence=[{"tool": "ml_score", "content": {"p": 0.97}}],
        has_screenshot=shot,
    )


class FakeStore:
    def __init__(self) -> None:
        self.reports = [make_report("r1"), make_report("r2", shot=False)]
        self.entries = [
            BlocklistEntry(
                host="x.test", reason="фишинг", added_by="agent", added_at=datetime.now(UTC)
            )
        ]
        self.error: BaseException | None = None
        self.limits: list[int] = []

    async def ensure_schema(self) -> None: ...

    async def list_reports(self, limit: int = 20) -> list[Report]:
        if self.error:
            raise self.error
        self.limits.append(limit)
        return self.reports[:limit]

    async def get_report(self, report_id: str) -> Report | None:
        return next((r for r in self.reports if r.report_id == report_id), None)

    async def report_screenshot(self, report_id: str) -> bytes | None:
        report = await self.get_report(report_id)
        return PNG if report and report.has_screenshot else None

    async def blocklist_list(self, limit: int = 100) -> list[BlocklistEntry]:
        return self.entries[:limit]

    async def save_report(self, report: NewReport, screenshot: bytes | None) -> Report:
        raise NotImplementedError

    async def host_history(self, host: str):
        raise NotImplementedError

    async def blocklist_get(self, host: str) -> BlocklistEntry | None:
        raise NotImplementedError

    async def blocklist_add(self, host: str, reason: str, added_by: str) -> BlocklistEntry:
        raise NotImplementedError

    async def blocklist_remove(self, host: str) -> bool:
        raise NotImplementedError


class FakeQuick:
    """Быстрая проверка-заглушка: запоминает адреса, отдаёт заданный уровень."""

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.level = Level.SUSPICIOUS

    async def check(self, url: str) -> QuickVerdict:
        self.urls.append(url)
        return QuickVerdict(
            url=url,
            host="x.test",
            level=self.level,
            reason="тест",
            ml_probability=0.99,
            host_only_probability=0.59,
            trigger_score=0.59,
            threshold=0.9,
            popular=Popularity(in_top=True, rank=33),
        )


class FakeRuntime:
    def __init__(self) -> None:
        self.agent = FakeAgent()
        self.store = FakeStore()
        self.quick = FakeQuick()
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
async def http(runtime: FakeRuntime) -> AsyncIterator[AsyncClient]:
    get_settings.cache_clear()

    async def open_runtime(settings: object) -> FakeRuntime:
        return runtime

    app = service.create_app(open_runtime)
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        if lines[0].startswith(":"):
            continue
        name = lines[0].removeprefix("event: ")
        events.append((name, json.loads(lines[1].removeprefix("data: "))))
    return events


# --- Жизненный цикл и статика ---------------------------------------------------


async def test_runtime_is_closed_on_shutdown(runtime: FakeRuntime) -> None:
    async def open_runtime(settings: object) -> FakeRuntime:
        return runtime

    async with LifespanManager(service.create_app(open_runtime)):
        assert not runtime.closed

    assert runtime.closed


async def test_healthz(http: AsyncClient) -> None:
    response = await http.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_index_serves_the_chat_page(http: AsyncClient) -> None:
    response = await http.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Аналитик фишинга" in response.text
    assert "/static/app.js" in response.text


async def test_static_assets_and_security_headers(http: AsyncClient) -> None:
    script = await http.get("/static/app.js")
    markdown = await http.get("/static/markdown.js")

    assert script.status_code == markdown.status_code == 200
    # Страница не должна исполнять ничего, кроме собственных скриптов
    assert "script-src 'self'" in script.headers["content-security-policy"]
    assert script.headers["x-content-type-options"] == "nosniff"
    assert "x-request-id" in script.headers


async def test_chat_page_never_puts_raw_text_into_innerhtml() -> None:
    """Текст модели — недоверенный (его мог подсунуть атакующий сайт): innerHTML запрещён."""
    for name in ("app.js", "markdown.js"):
        source = (service.STATIC_DIR / name).read_text()
        assert "innerHTML" not in source
        assert "insertAdjacentHTML" not in source
        assert "document.write" not in source


# --- POST /chat ------------------------------------------------------------------


async def test_chat_returns_reply_and_passes_message(http: AsyncClient, runtime: FakeRuntime):
    response = await http.post(f"{API}/chat", json={"session_id": "abc-1", "message": "Привет"})

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "abc-1"
    assert body["steps"][0]["tool"] == "ml_score"
    assert body["report_id"] == "r1"
    assert runtime.agent.chats == [("abc-1", "Привет", [])]


async def test_chat_generates_session_id_when_absent(http: AsyncClient, runtime: FakeRuntime):
    response = await http.post(f"{API}/chat", json={"message": "Привет"})

    session_id = response.json()["session_id"]
    assert service.SESSION_ID_RE.match(session_id)
    assert runtime.agent.chats[0][0] == session_id


async def test_chat_decodes_images(http: AsyncClient, runtime: FakeRuntime):
    images = [b64(PNG), "data:image/jpeg;base64," + b64(JPEG), b64(WEBP)]

    response = await http.post(f"{API}/chat", json={"message": "что это", "images": images})

    assert response.status_code == 200
    assert runtime.agent.chats[0][2] == [PNG, JPEG, WEBP]


@pytest.mark.parametrize(
    "images",
    [
        [b64(PNG)] * 4,  # больше трёх
        [b64(b"GIF89a" + b"\x00" * 32)],  # не тот тип
        [b64(b"%PDF-1.7 " + b"\x00" * 32)],
        [b64(PNG + b"\x00" * (4 * 1024 * 1024))],  # крупнее 4 МБ
        ["это не base64!!"],
        [""],
        [123],
    ],
    ids=["four", "gif", "pdf", "too-big", "not-base64", "empty", "not-a-string"],
)
async def test_chat_rejects_bad_images(http: AsyncClient, runtime: FakeRuntime, images):
    response = await http.post(f"{API}/chat", json={"message": "x", "images": images})

    assert response.status_code == 422
    assert runtime.agent.chats == []


@pytest.mark.parametrize("session_id", ["../etc/passwd", "a b", "x" * 65, "сессия", "a;b", ""])
async def test_chat_rejects_unsafe_session_id(http: AsyncClient, session_id):
    response = await http.post(f"{API}/chat", json={"session_id": session_id, "message": "x"})

    assert response.status_code == 422


@pytest.mark.parametrize("message", ["", "x" * 4001])
async def test_chat_rejects_bad_message_length(http: AsyncClient, message):
    response = await http.post(f"{API}/chat", json={"message": message})

    assert response.status_code == 422


async def test_llm_failure_is_502_with_friendly_text(
    http: AsyncClient, runtime: FakeRuntime, json_log
):
    runtime.agent.error = RuntimeError("openai.APIConnectionError: secret-host:443")

    response = await http.post(f"{API}/chat", json={"message": "x"})

    assert response.status_code == 502
    assert response.json()["detail"] == service.LLM_UNAVAILABLE
    assert "secret-host" not in response.text
    # Подробности остаются в логе
    assert json_log.find("secret-host")


async def test_database_failure_is_503(http: AsyncClient, runtime: FakeRuntime):
    runtime.agent.error = ConnectionRefusedError("postgres down")

    response = await http.post(f"{API}/chat", json={"message": "x"})

    assert response.status_code == 503
    assert response.json()["detail"] == service.STORAGE_UNAVAILABLE


# --- POST /chat/stream -----------------------------------------------------------


async def test_stream_emits_events_in_order_then_reply(http: AsyncClient):
    response = await http.post(f"{API}/chat/stream", json={"session_id": "s1", "message": "x"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "thinking",
        "tool_start",
        "tool_end",
        "final",
        "reply",
    ]
    assert events[1][1] == {"tool": "ml_score"}
    assert events[2][1]["summary"] == "p=0.97"
    assert events[-1][1]["session_id"] == "s1"
    assert events[-1][1]["steps"][0]["tool"] == "ml_score"


async def test_stream_reports_llm_failure_as_error_event(http: AsyncClient, runtime: FakeRuntime):
    runtime.agent.error = RuntimeError("boom")

    response = await http.post(f"{API}/chat/stream", json={"message": "x"})

    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert events[-1][1] == {"status": 502, "message": service.LLM_UNAVAILABLE}
    assert "reply" not in [name for name, _ in events]


async def test_stream_validates_like_chat(http: AsyncClient):
    response = await http.post(f"{API}/chat/stream", json={"message": ""})

    assert response.status_code == 422


async def test_stream_sends_keepalive_while_agent_is_silent(
    http: AsyncClient, runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(service, "KEEPALIVE_SECONDS", 0.02)
    runtime.agent.delay = 0.1

    response = await http.post(f"{API}/chat/stream", json={"message": "x"})

    assert ": keepalive" in response.text
    assert parse_sse(response.text)[-1][0] == "reply"


async def test_closing_the_stream_cancels_the_investigation(
    runtime: FakeRuntime,
):
    runtime.agent.delay = 30

    async def run(sink):
        return await runtime.agent.chat("s1", "x", on_event=sink)

    stream = service.event_stream(run)
    assert (await anext(stream)).startswith("event: thinking")
    await stream.aclose()

    assert runtime.agent.cancelled


# --- POST /confirm ---------------------------------------------------------------


@pytest.mark.parametrize(("approved", "text"), [(True, "Выполнено"), (False, "Отменено")])
async def test_confirm_approves_or_rejects(
    http: AsyncClient, runtime: FakeRuntime, approved: bool, text: str
):
    body = {"session_id": "s1", "action_id": "act-1", "approved": approved}

    response = await http.post(f"{API}/confirm", json=body)

    assert response.status_code == 200
    assert response.json()["text"] == text
    assert runtime.agent.confirms == [("s1", "act-1", approved)]


async def test_confirm_unknown_action_is_404(http: AsyncClient, runtime: FakeRuntime):
    runtime.agent.error = LookupError("нет такого действия")

    response = await http.post(
        f"{API}/confirm", json={"session_id": "s1", "action_id": "nope", "approved": True}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == service.UNKNOWN_ACTION


async def test_confirm_llm_failure_is_502(http: AsyncClient, runtime: FakeRuntime):
    runtime.agent.error = RuntimeError("gateway down")

    response = await http.post(
        f"{API}/confirm", json={"session_id": "s1", "action_id": "a", "approved": True}
    )

    assert response.status_code == 502


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "../x", "action_id": "a", "approved": True},
        {"session_id": "s1", "action_id": "", "approved": True},
        {"session_id": "s1", "action_id": "a"},
    ],
)
async def test_confirm_validates_body(http: AsyncClient, body):
    assert (await http.post(f"{API}/confirm", json=body)).status_code == 422


# --- Артефакты -------------------------------------------------------------------


async def test_artifact_is_served_as_png(http: AsyncClient):
    response = await http.get(f"{API}/sessions/s1/artifacts/screenshot:x.test")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == PNG


async def test_artifact_of_non_latin_host_is_served(http: AsyncClient):
    # У фишинга на похожих буквах хост нелатинский: скриншот нужен именно там
    response = await http.get(f"{API}/sessions/s1/artifacts/screenshot:пример.рф")

    assert response.status_code == 200
    assert response.content == PNG


@pytest.mark.parametrize(
    "path",
    [
        "sessions/s1/artifacts/screenshot:missing.test",  # нет такого артефакта
        "sessions/other/artifacts/screenshot:x.test",  # чужая сессия
        "sessions/s1/artifacts/secret.txt",  # имя не по шаблону
        "sessions/s1/artifacts/screenshot:a%20b",  # символы вне шаблона
        "sessions/s.1/artifacts/screenshot:x.test",  # плохой session_id
    ],
)
async def test_artifact_404(http: AsyncClient, path: str):
    assert (await http.get(f"{API}/{path}")).status_code == 404


# --- Отчёты и блок-лист ----------------------------------------------------------


async def test_reports_list_and_limit(http: AsyncClient, runtime: FakeRuntime):
    response = await http.get(f"{API}/reports?limit=1")

    assert response.status_code == 200
    assert [r["report_id"] for r in response.json()] == ["r1"]
    assert response.json()[0]["verdict"] == "phishing"
    assert runtime.store.limits == [1]


async def test_reports_default_limit_and_validation(http: AsyncClient, runtime: FakeRuntime):
    assert (await http.get(f"{API}/reports")).status_code == 200
    assert runtime.store.limits == [20]
    assert (await http.get(f"{API}/reports?limit=0")).status_code == 422
    assert (await http.get(f"{API}/reports?limit=101")).status_code == 422


async def test_report_by_id_and_404(http: AsyncClient):
    found = await http.get(f"{API}/reports/r1")
    missing = await http.get(f"{API}/reports/nope")
    unsafe = await http.get(f"{API}/reports/a.b")

    assert found.status_code == 200
    assert found.json()["summary"].startswith("## Итог")
    assert missing.status_code == 404
    assert unsafe.status_code == 404


async def test_report_screenshot(http: AsyncClient):
    ok = await http.get(f"{API}/reports/r1/screenshot.png")
    no_shot = await http.get(f"{API}/reports/r2/screenshot.png")
    missing = await http.get(f"{API}/reports/nope/screenshot.png")

    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/png"
    assert ok.content == PNG
    assert no_shot.status_code == missing.status_code == 404


async def test_reports_database_failure_is_503(http: AsyncClient, runtime: FakeRuntime):
    runtime.store.error = TimeoutError("pool")

    response = await http.get(f"{API}/reports")

    assert response.status_code == 503
    assert response.json()["detail"] == service.STORAGE_UNAVAILABLE


async def test_blocklist(http: AsyncClient):
    response = await http.get(f"{API}/blocklist")

    assert response.status_code == 200
    assert response.json()[0]["host"] == "x.test"
    assert response.json()[0]["added_by"] == "agent"


async def test_nothing_else_is_published(http: AsyncClient):
    """Это стенд без аутентификации: наружу только перечисленное."""
    for path in ("/docs-secret", "/.env", "/static/../service.py", f"{API}/store", "/metrics"):
        assert (await http.get(path)).status_code == 404


# --- Быстрая проверка -----------------------------------------------------------


async def test_quick_check_returns_verdict(http: AsyncClient, runtime: FakeRuntime) -> None:
    response = await http.post(f"{API}/quick-check", json={"url": "https://x.test/a?b=1"})

    assert response.status_code == 200
    body = response.json()
    assert body["level"] == "suspicious"
    assert body["trigger_score"] == 0.59
    assert body["popular"] == {"in_top": True, "rank": 33, "user_content_platform": False}
    assert body["blocklisted"] is False
    assert runtime.quick.urls == ["https://x.test/a?b=1"]


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://x.test/",
        "javascript:alert(1)",
        "x.test",
        "http://",
        "http://a b.test/",
        "https://x.test/" + "a" * 2048,
        "http://[bad/",
    ],
)
async def test_quick_check_rejects_invalid_url(
    http: AsyncClient, runtime: FakeRuntime, url: str
) -> None:
    response = await http.post(f"{API}/quick-check", json={"url": url})

    assert response.status_code == 422
    assert runtime.quick.urls == []
