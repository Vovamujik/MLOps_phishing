"""PlaywrightScreenshotter: политика запросов и жизненный цикл без настоящего Chromium."""

import pytest
from playwright.async_api import Browser
from playwright.async_api import Error as PlaywrightError

from mlops_phishing.agent.browser import NETWORK_IDLE_MS, PlaywrightScreenshotter, RequestPolicy
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import UrlGuard
from mlops_phishing.config import Settings

from .agent_fakes import make_guard

PUBLIC = "93.184.216.34"
GUARD_TABLE = {"evil.test": [PUBLIC], "db.internal": ["10.0.0.9"]}


async def test_policy_allows_public_http_and_https():
    policy = RequestPolicy(make_guard(GUARD_TABLE))

    assert await policy.allows("https://evil.test/a.png")
    assert await policy.allows("http://evil.test:8080/x")


@pytest.mark.parametrize(
    "url",
    [
        "http://db.internal/",
        "http://127.0.0.1:5432/",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "data:text/html,hi",
        "blob:https://evil.test/1",
        "ftp://evil.test/",
        "http://gone.test/",
    ],
)
async def test_policy_blocks_internal_unresolvable_and_non_http(url):
    assert not await RequestPolicy(make_guard(GUARD_TABLE)).allows(url)


async def test_policy_caches_decision_per_origin():
    calls: list[str] = []

    async def resolver(host: str, port: int) -> list[str]:
        calls.append(host)
        return [PUBLIC]

    policy = RequestPolicy(UrlGuard((), resolver))

    for path in ("/a", "/b", "/c"):
        assert await policy.allows(f"https://evil.test{path}")
    assert await policy.allows("https://other.test/")

    assert calls == ["evil.test", "other.test"]


# --- Жизненный цикл ---------------------------------------------------------


class FakeRoute:
    def __init__(self, url: str) -> None:
        self.request = type("Request", (), {"url": url})()
        self.actions: list[str] = []

    async def continue_(self) -> None:
        self.actions.append("continue")

    async def abort(self, reason: str) -> None:
        self.actions.append(f"abort:{reason}")


class FakePage:
    def __init__(self, fail_goto: Exception | None = None, fail_idle: bool = False) -> None:
        self.fail_goto = fail_goto
        self.fail_idle = fail_idle
        self.handler = None
        self.calls: list[tuple] = []

    async def route(self, pattern: str, handler) -> None:
        self.handler = handler
        self.calls.append(("route", pattern))

    async def route_web_socket(self, pattern: str, handler) -> None:
        self.calls.append(("websocket", pattern))

    async def goto(self, url: str, **options: object) -> None:
        self.calls.append(("goto", url, options))
        if self.fail_goto is not None:
            raise self.fail_goto

    async def wait_for_load_state(self, state: str, **options: object) -> None:
        self.calls.append(("idle", state, options))
        if self.fail_idle:
            raise PlaywrightError("Timeout 2000ms exceeded")

    async def screenshot(self, type: str, full_page: bool) -> bytes:
        self.calls.append(("screenshot", type, full_page))
        return b"\x89PNG-data"


class FakeContext:
    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.closed = False

    async def new_page(self) -> FakePage:
        return self.page

    async def close(self) -> None:
        self.closed = True


class FakeBrowser:
    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.contexts: list[FakeContext] = []
        self.context_args: list[dict] = []
        self.closed = False
        self.connected = True

    def is_connected(self) -> bool:
        return self.connected

    async def new_context(self, **kwargs) -> FakeContext:
        self.context_args.append(kwargs)
        self.contexts.append(FakeContext(self.page))
        return self.contexts[-1]

    async def close(self) -> None:
        self.closed = True


class FakePlaywright:
    stopped = False

    async def stop(self) -> None:
        self.stopped = True


class Screenshotter(PlaywrightScreenshotter):
    """Вместо запуска Chromium отдаёт подменный браузер."""

    def __init__(self, page: FakePage, launch_error: Exception | None = None) -> None:
        super().__init__(Settings(agent_fetch_timeout=4), make_guard(GUARD_TABLE))
        self.fake = FakeBrowser(page)
        self.launches = 0
        self.launch_error = launch_error

    async def _launch(self) -> Browser:
        self.launches += 1
        if self.launch_error is not None:
            raise self.launch_error
        self._playwright = FakePlaywright()
        return self.fake  # type: ignore[return-value]


async def test_capture_returns_png_of_the_visible_area_in_a_clean_context():
    page = FakePage()
    shooter = Screenshotter(page)

    png = await shooter.capture("https://evil.test/login")

    assert png == b"\x89PNG-data"
    assert shooter.fake.context_args == [
        {
            "viewport": {"width": 1280, "height": 800},
            "accept_downloads": False,
            "service_workers": "block",
        }
    ]
    assert (
        "goto",
        "https://evil.test/login",
        {"timeout": 4000, "wait_until": "domcontentloaded"},
    ) in page.calls
    assert ("idle", "networkidle", {"timeout": NETWORK_IDLE_MS}) in page.calls
    assert ("screenshot", "png", False) in page.calls
    assert ("websocket", "**/*") in page.calls
    assert shooter.fake.contexts[0].closed


async def test_browser_is_started_once_and_every_snapshot_gets_its_own_context():
    shooter = Screenshotter(FakePage())

    await shooter.capture("https://evil.test/1")
    await shooter.capture("https://evil.test/2")

    assert shooter.launches == 1
    assert len(shooter.fake.contexts) == 2
    assert all(context.closed for context in shooter.fake.contexts)


async def test_network_that_never_settles_does_not_fail_the_snapshot():
    shooter = Screenshotter(FakePage(fail_idle=True))

    assert await shooter.capture("https://evil.test/") == b"\x89PNG-data"


async def test_page_requests_pass_through_the_policy():
    page = FakePage()
    await Screenshotter(page).capture("https://evil.test/")

    allowed, internal, local_file = (
        FakeRoute("https://evil.test/logo.png"),
        FakeRoute("http://db.internal:5432/"),
        FakeRoute("file:///etc/passwd"),
    )
    for route in (allowed, internal, local_file):
        await page.handler(route)

    assert allowed.actions == ["continue"]
    assert internal.actions == ["abort:blockedbyclient"]
    assert local_file.actions == ["abort:blockedbyclient"]


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            PlaywrightError("Timeout 4000ms exceeded.\nCall log: secret details"),
            "за отведённое время",
        ),
        (PlaywrightError("net::ERR_NAME_NOT_RESOLVED"), "не удалось открыть"),
    ],
)
async def test_browser_errors_become_short_tool_errors_and_context_is_closed(error, text):
    shooter = Screenshotter(FakePage(fail_goto=error))

    with pytest.raises(ToolError, match=text) as caught:
        await shooter.capture("https://evil.test/")

    assert "secret" not in str(caught.value)
    assert shooter.fake.contexts[0].closed


async def test_launch_failure_is_a_tool_error_and_is_retried_next_time():
    shooter = Screenshotter(FakePage(), launch_error=PlaywrightError("Executable doesn't exist"))

    with pytest.raises(ToolError, match="Браузер для скриншотов недоступен"):
        await shooter.capture("https://evil.test/")

    shooter.launch_error = None
    assert await shooter.capture("https://evil.test/") == b"\x89PNG-data"
    assert shooter.launches == 2


async def test_aclose_closes_browser_and_driver_and_is_repeatable():
    shooter = Screenshotter(FakePage())
    await shooter.capture("https://evil.test/")
    playwright = shooter._playwright

    await shooter.aclose()
    await shooter.aclose()

    assert shooter.fake.closed
    assert playwright.stopped
    assert shooter._browser is None


async def test_crashed_browser_is_relaunched_on_next_capture():
    shooter = Screenshotter(FakePage())
    await shooter.capture("https://evil.test/")
    assert shooter.launches == 1

    # Chromium упал: объект браузера остался, но соединения с ним нет
    shooter.fake.connected = False
    old_playwright = shooter._playwright
    shooter.fake = FakeBrowser(FakePage())
    png = await shooter.capture("https://evil.test/")

    assert png == b"\x89PNG-data"
    assert shooter.launches == 2
    assert old_playwright.stopped
