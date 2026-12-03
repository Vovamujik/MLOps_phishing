"""PlaywrightScreenshotter: скриншот страницы в headless Chromium.

Браузер выполняет JavaScript чужой страницы, поэтому каждый снимок идёт в новом пустом
контексте (без куков и хранилища, без загрузок и service worker), а каждый сетевой запрос
страницы проходит проверку UrlGuard: страница не может ни редиректом, ни картинкой,
ни fetch() обратиться к внутренним сервисам.

Строки, которые управляют настоящим браузером, не покрыты юнит-тестами (pragma: no cover):
им нужен установленный Chromium, он проверяется в Docker при интеграции.
"""

import asyncio
import logging
from collections.abc import Sequence
from contextlib import suppress
from urllib.parse import urlsplit

from playwright.async_api import Browser, BrowserContext, Playwright, Route, async_playwright
from playwright.async_api import Error as PlaywrightError

from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import SCHEMES, UrlGuard
from mlops_phishing.config import Settings

log = logging.getLogger(__name__)

VIEWPORT = {"width": 1280, "height": 800}
# Ожидание «тишины» сети после загрузки: страницы с вечными опросами не держат снимок
NETWORK_IDLE_MS = 2000


class RequestPolicy:
    """Решает, пускать ли запрос страницы. Результаты по хосту кэшируются на время снимка."""

    def __init__(self, guard: UrlGuard) -> None:
        self._guard = guard
        self._decisions: dict[str, bool] = {}

    async def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme not in SCHEMES:
            return False
        key = f"{parts.scheme}://{parts.netloc}".lower()
        if key not in self._decisions:
            try:
                await self._guard.check(url)
            except ToolError:
                self._decisions[key] = False
            else:
                self._decisions[key] = True
        return self._decisions[key]


class PlaywrightScreenshotter:
    """Реализует протокол Screenshotter. Браузер запускается при первом снимке."""

    def __init__(
        self, settings: Settings, guard: UrlGuard, launch_args: Sequence[str] = ()
    ) -> None:
        self._timeout_ms = settings.agent_fetch_timeout * 1000
        self._guard = guard
        self._launch_args = list(launch_args)
        self._lock = asyncio.Lock()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def capture(self, url: str) -> bytes:
        """PNG видимой области страницы. ToolError с коротким текстом, если снять не вышло."""
        browser = await self._ensure_browser()
        context = await browser.new_context(
            viewport=VIEWPORT, accept_downloads=False, service_workers="block"
        )
        try:
            return await self._shoot(context, url)
        except PlaywrightError as exc:
            log.warning("Скриншот %s не снят: %s", url, exc)
            raise ToolError(_reason(exc)) from exc
        finally:
            await context.close()

    async def aclose(self) -> None:
        async with self._lock:
            await self._dispose()

    async def _dispose(self) -> None:
        """Закрыть браузер и драйвер. Вызывается под блокировкой."""
        if self._browser is not None:
            # Закрытие уже отключённого браузера может упасть: это не повод терять драйвер
            with suppress(PlaywrightError):
                await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._browser = self._playwright = None

    async def _shoot(self, context: BrowserContext, url: str) -> bytes:
        page = await context.new_page()
        policy = RequestPolicy(self._guard)

        async def route(route: Route) -> None:
            if await policy.allows(route.request.url):
                await route.continue_()
            else:
                await route.abort("blockedbyclient")

        await page.route("**/*", route)
        # WebSocket в route не попадает: закрываем соединение сразу
        await page.route_web_socket("**/*", lambda socket: socket.close())
        await page.goto(url, timeout=self._timeout_ms, wait_until="domcontentloaded")
        # Сеть не затихла за отведённое время: снимаем то, что загрузилось
        with suppress(PlaywrightError):
            await page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_MS)
        # Только видимая область: размер снимка ограничен окном
        return await page.screenshot(type="png", full_page=False)

    async def _ensure_browser(self) -> Browser:
        async with self._lock:
            # Упавший Chromium (OOM, сбой рендера чужой страницы) остаётся объектом, но
            # отключённым: без перезапуска все скриншоты падали бы до рестарта сервиса
            if self._browser is not None and not self._browser.is_connected():
                log.warning("Chromium отключился, запускаем заново")
                await self._dispose()
            if self._browser is None:
                try:
                    self._browser = await self._launch()
                except PlaywrightError as exc:
                    log.error("Chromium не запустился: %s", exc)
                    raise ToolError("Браузер для скриншотов недоступен") from exc
            return self._browser

    async def _launch(self) -> Browser:  # pragma: no cover — запускает настоящий Chromium
        self._playwright = await async_playwright().start()
        return await self._playwright.chromium.launch(headless=True, args=self._launch_args)


def _reason(exc: PlaywrightError) -> str:
    """Короткая причина для модели: полный текст ошибки Playwright длинный и с логом вызовов."""
    if "Timeout" in str(exc):
        return "Страница не загрузилась за отведённое время, скриншота нет"
    return "Страницу не удалось открыть в браузере, скриншота нет"
