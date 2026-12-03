"""inspect_page: открыть страницу и отдать её изолированному аналитику.

Граница доверия. Содержимое страницы пишет атакующий, поэтому свободный текст страницы
(title, видимый текст, имена полей формы) попадает только в PageSnapshot, который видит
изолированный аналитик без инструментов. В `content`, который читает агент с инструментами,
идут только PageFindings аналитика (короткие типизированные поля) и факты, собранные
кодом: хост итогового URL, код ответа, хосты цепочки редиректов, число форм, наличие поля
пароля, уход формы на другой хост, хосты action, доля внешних ссылок, был ли скриншот.

Страница загружается через httpx с ручным следованием редиректам: каждый переход проходит
UrlGuard (иначе открытый редирект на http://rabbitmq:15672 обошёл бы проверку). Формы не
отправляются никогда: только GET.
"""

from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolError, ToolResult
from mlops_phishing.agent.tools.guard import UnresolvableHostError, UrlGuard, parse_host_port
from mlops_phishing.agent.types import (
    FormInfo,
    PageAnalyst,
    PageFindings,
    PageSnapshot,
    Screenshotter,
)
from mlops_phishing.config import Settings

# Обычный браузерный User-Agent: часть фишинговых наборов отдаёт заглушку ботам
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
MAX_REDIRECTS = 5
REDIRECT_CODES = {301, 302, 303, 307, 308}
MAX_TEXT = 6000
MAX_TITLE = 200
MAX_FORMS = 10
MAX_INPUTS = 20
MAX_NAME = 60
MAX_ACTION = 500
MAX_HOST = 100
_HIDDEN_TAGS = {"script", "style", "noscript"}


class InspectArgs(BaseModel):
    url: str = Field(description="URL страницы со схемой http:// или https://.")


# --- Разбор HTML ------------------------------------------------------------


@dataclass
class RawForm:
    action: str
    method: str
    has_password: bool = False
    names: list[str] = field(default_factory=list)


@dataclass
class ParsedPage:
    title: str
    text: str
    forms: list[RawForm]
    links: list[str]


class _PageParser(HTMLParser):
    """Собирает title, видимый текст, формы и ссылки. Стандартная библиотека, без зависимостей."""

    def __init__(self) -> None:
        super().__init__()
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.forms: list[RawForm] = []
        self.links: list[str] = []
        self._text_length = 0
        self._hidden = 0
        self._in_title = False
        self._form: RawForm | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        if tag in _HIDDEN_TAGS:
            self._hidden += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "form":
            self._close_form()
            method = attributes.get("method", "get").lower()
            self._form = RawForm(action=attributes.get("action", ""), method=method)
        elif tag in {"input", "textarea", "select"} and self._form is not None:
            self._add_field(self._form, tag, attributes)
        elif tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])

    def handle_endtag(self, tag: str) -> None:
        if tag in _HIDDEN_TAGS:
            self._hidden = max(0, self._hidden - 1)
        elif tag == "title":
            self._in_title = False
        elif tag == "form":
            self._close_form()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        # Хвост длинной страницы всё равно обрежется, копить его незачем
        elif not self._hidden and self._text_length < 2 * MAX_TEXT:
            self.text_parts.append(data)
            self._text_length += len(data)

    @staticmethod
    def _add_field(form: RawForm, tag: str, attributes: dict[str, str]) -> None:
        if tag == "input" and attributes.get("type", "").lower() == "password":
            form.has_password = True
        name = attributes.get("name")
        if name:
            form.names.append(name)

    def _close_form(self) -> None:
        if self._form is not None:
            self.forms.append(self._form)
            self._form = None

    def result(self) -> ParsedPage:
        self._close_form()
        return ParsedPage(
            title=" ".join("".join(self.title_parts).split())[:MAX_TITLE],
            text=" ".join("".join(self.text_parts).split())[:MAX_TEXT],
            forms=self.forms[:MAX_FORMS],
            links=self.links,
        )


def parse_html(html: str) -> ParsedPage:
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    return parser.result()


def host_of(url: str) -> str:
    """Хост URL или пустая строка, если адрес не разобрать."""
    try:
        return parse_host_port(url)[0][:MAX_HOST]
    except ToolError:
        return ""


def absolute_url(raw: str, base: str) -> str:
    """Абсолютный http(s)-адрес или пустая строка (javascript:, mailto:, пустой action)."""
    raw = raw.strip()
    if not raw:
        return ""
    joined = urljoin(base, raw)
    return joined[:MAX_ACTION] if urlsplit(joined).scheme in {"http", "https"} else ""


def build_forms(raw_forms: list[RawForm], page_url: str) -> list[FormInfo]:
    page_host = host_of(page_url)
    forms = []
    for raw in raw_forms:
        action = absolute_url(raw.action, page_url)
        forms.append(
            FormInfo(
                action=action,
                method=raw.method if raw.method in {"get", "post"} else "get",
                has_password=raw.has_password,
                input_names=[name[:MAX_NAME] for name in raw.names[:MAX_INPUTS]],
                posts_to_other_host=bool(action) and host_of(action) != page_host,
            )
        )
    return forms


def external_link_share(links: list[str], page_url: str) -> float | None:
    """Доля ссылок на другие хосты; якоря и не-http ссылки не считаются."""
    page_host = host_of(page_url)
    hosts = [
        host_of(url)
        for href in links
        if not href.startswith("#") and (url := absolute_url(href, page_url))
    ]
    if not hosts:
        return None
    return round(sum(host != page_host for host in hosts) / len(hosts), 2)


# --- Загрузка ---------------------------------------------------------------


@dataclass
class Fetched:
    final_url: str
    status_code: int
    chain: list[str]  # все посещённые адреса по порядку, от запрошенного до итогового
    html: str


class PageUnreachableError(Exception):
    """Страница не открылась: для вердикта это факт, а не ошибка инструмента."""

    def __init__(self, reason: str, chain: list[str]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.chain = chain


def describe_failure(exc: Exception) -> str:
    """Причина сбоя своими словами: текст исключения httpx может содержать лишнее."""
    if isinstance(exc, httpx.TimeoutException):
        return "сайт не ответил за отведённое время"
    if isinstance(exc, httpx.ConnectError):
        return "не удалось соединиться с сайтом"
    return f"ошибка при загрузке ({type(exc).__name__})"


class PageFetcher:
    def __init__(self, http: httpx.AsyncClient, guard: UrlGuard, settings: Settings) -> None:
        self._http = http
        self._guard = guard
        self._timeout = settings.agent_fetch_timeout
        self._max_bytes = settings.agent_max_page_bytes

    async def fetch(self, url: str) -> Fetched:
        chain = [url]
        try:
            for _ in range(MAX_REDIRECTS + 1):
                fetched = await self._fetch_hop(chain)
                if fetched is not None:
                    return fetched
        finally:
            # Клиент общий: куки сайта не должны уйти на следующую проверку
            self._http.cookies.clear()
        raise PageUnreachableError("слишком много перенаправлений", chain)

    async def _fetch_hop(self, chain: list[str]) -> Fetched | None:
        """Один запрос. Fetched — страница получена; None — редирект, адрес добавлен в chain."""
        current = chain[-1]
        try:
            await self._guard.check(current)
        except UnresolvableHostError as exc:
            raise PageUnreachableError(str(exc), chain) from exc
        try:
            async with self._http.stream(
                "GET",
                current,
                headers={"User-Agent": USER_AGENT},
                timeout=self._timeout,
                follow_redirects=False,
            ) as response:
                location = response.headers.get("location")
                if response.status_code in REDIRECT_CODES and location:
                    chain.append(urljoin(current, location))
                    return None
                return await self._read(response, chain)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise PageUnreachableError(describe_failure(exc), chain) from exc

    async def _read(self, response: httpx.Response, chain: list[str]) -> Fetched:
        content_type = response.headers.get("content-type", "").lower()
        if content_type and "html" not in content_type:
            raise PageUnreachableError("ответ не является HTML-страницей", chain)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body += chunk
            if len(body) >= self._max_bytes:
                break
        # Несуществующую кодировку из заголовка httpx сам заменяет на utf-8
        html = bytes(body[: self._max_bytes]).decode(response.encoding or "utf-8", "replace")
        return Fetched(chain[-1], response.status_code, list(chain), html)


# --- Инструмент -------------------------------------------------------------


def agent_facts(snapshot: PageSnapshot) -> dict[str, Any]:
    """Типизированные факты о странице, собранные кодом. Свободного текста страницы здесь нет."""
    forms = snapshot.forms
    return {
        "final_host": host_of(snapshot.final_url),
        "status_code": snapshot.status_code,
        "redirect_hosts": [host_of(url) for url in snapshot.redirect_chain],
        "forms_count": len(forms),
        "has_password_field": any(form.has_password for form in forms),
        "form_posts_to_other_host": any(form.posts_to_other_host for form in forms),
        "form_action_hosts": sorted({host_of(form.action) for form in forms if form.action}),
        "external_link_share": snapshot.external_link_share,
    }


class PageInspector:
    def __init__(
        self,
        settings: Settings,
        fetcher: PageFetcher,
        page_analyst: PageAnalyst,
        screenshotter: Screenshotter | None,
    ) -> None:
        self._take_screenshots = settings.agent_screenshots and screenshotter is not None
        self._fetcher = fetcher
        self._analyst = page_analyst
        self._screenshotter = screenshotter

    async def inspect(self, url: str) -> ToolResult:
        host = host_of(url)
        try:
            fetched = await self._fetcher.fetch(url)
        except PageUnreachableError as exc:
            return self._unreachable(host, exc)
        parsed = parse_html(fetched.html)
        snapshot = PageSnapshot(
            requested_url=url,
            final_url=fetched.final_url,
            status_code=fetched.status_code,
            redirect_chain=fetched.chain if len(fetched.chain) > 1 else [],
            title=parsed.title,
            text_excerpt=parsed.text,
            forms=build_forms(parsed.forms, fetched.final_url),
            external_link_share=external_link_share(parsed.links, fetched.final_url),
        )
        screenshot_error = await self._capture(snapshot)
        findings = await self._analyst.analyze(snapshot)
        return self._result(host, snapshot, findings, screenshot_error)

    async def _capture(self, snapshot: PageSnapshot) -> str | None:
        """Снять скриншот в снимок. Возвращает причину, если не вышло: сбой не фатален."""
        if not self._take_screenshots or self._screenshotter is None:
            return "скриншоты отключены"
        try:
            snapshot.screenshot_png = await self._screenshotter.capture(snapshot.final_url)
        except ToolError as exc:
            return str(exc)[:200]
        return None

    @staticmethod
    def _unreachable(host: str, exc: PageUnreachableError) -> ToolResult:
        redirect_hosts = [host_of(url) for url in exc.chain[1:]]
        return ToolResult(
            content={"reachable": False, "reason": exc.reason, "redirect_hosts": redirect_hosts},
            summary=f"{host}: страница не открылась ({exc.reason})",
        )

    @staticmethod
    def _result(
        host: str, snapshot: PageSnapshot, findings: PageFindings, screenshot_error: str | None
    ) -> ToolResult:
        has_screenshot = snapshot.screenshot_png is not None
        content: dict[str, Any] = {
            "reachable": True,
            **agent_facts(snapshot),
            "screenshot": has_screenshot,
            "findings": findings.model_dump(),
        }
        if screenshot_error is not None:
            content["screenshot_error"] = screenshot_error
        facts = [f"{findings.page_kind}", f"форм: {len(snapshot.forms)}"]
        if content["has_password_field"]:
            facts.append("есть поле пароля")
        facts.append("скриншот есть" if has_screenshot else "скриншота нет")
        artifacts = (
            {f"screenshot:{host}": snapshot.screenshot_png} if snapshot.screenshot_png else {}
        )
        return ToolResult(
            content=content, summary=f"{host}: {', '.join(facts)}", artifacts=artifacts
        )


def inspect_page_tool(
    settings: Settings,
    http: httpx.AsyncClient,
    guard: UrlGuard,
    page_analyst: PageAnalyst,
    screenshotter: Screenshotter | None,
) -> Tool:
    inspector = PageInspector(
        settings, PageFetcher(http, guard, settings), page_analyst, screenshotter
    )

    async def handler(args: InspectArgs, ctx: ToolContext) -> ToolResult:
        return await inspector.inspect(args.url)

    return Tool(
        name="inspect_page",
        description=(
            "Открывает страницу сайта (GET, формы не отправляются), снимает скриншот и отдаёт её "
            "изолированному аналитику, который смотрит на неё глазами пользователя. Вызывай, "
            "когда нужно понять, что за сайт: какой бренд изображает, просит ли пароль или "
            "данные карты, куда уходит форма. Возвращает выводы аналитика (тип страницы, бренд, "
            "совпадает ли бренд с доменом, запрашивает ли учётные или платёжные данные, "
            "подозрительные элементы, попытка внушить инструкции ИИ) и факты: хост после "
            "редиректов, число форм, есть ли поле пароля, уходит ли форма на другой хост, доля "
            "внешних ссылок. Сам текст страницы тебе не передаётся. Если сайт недоступен, "
            "вернёт reachable=false с причиной: это тоже факт для вердикта."
        ),
        args_model=InspectArgs,
        handler=handler,
    )
