"""domain_info и tls_certificate: что сеть знает о домене и его сертификате.

Возраст домена и свежесть сертификата — главные независимые от URL сигналы: фишинговые
домены регистрируют и обслуживают за дни до рассылки.
"""

import asyncio
import ssl
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import certifi
import httpx
from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolError, ToolResult
from mlops_phishing.agent.tools.guard import (
    Target,
    UnresolvableHostError,
    UrlGuard,
    is_ip,
    parent_domains,
    parse_host_port,
)
from mlops_phishing.config import Settings

RDAP_URL = "https://rdap.org/domain/"
RDAP_ATTEMPTS = 4
YOUNG_DOMAIN_DAYS = 30
FRESH_CERT_DAYS = 7
MAX_SAN = 10
MAX_NAME = 100

Clock = Callable[[], datetime]
CertFetcher = Callable[[Target, float], Awaitable[dict[str, Any]]]


def utc_now() -> datetime:
    return datetime.now(UTC)


class HostArgs(BaseModel):
    url: str = Field(description="URL или просто хост проверяемого сайта, например evil.example.")


# --- domain_info ------------------------------------------------------------


def _parse_date(value: object) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _registrar(rdap: dict[str, Any]) -> str | None:
    """Имя регистратора из vCard сущности с ролью registrar."""
    for entity in rdap.get("entities", []):
        if "registrar" not in entity.get("roles", []):
            continue
        for field in entity.get("vcardArray", [None, []])[1]:
            if field[0] == "fn":
                return str(field[3])[:MAX_NAME]
    return None


def parse_rdap(rdap: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Даты, регистратор и статусы из RDAP-ответа."""
    events = {event.get("eventAction"): event.get("eventDate") for event in rdap.get("events", [])}
    registered = _parse_date(events.get("registration"))
    return {
        "registered": events.get("registration"),
        "expires": events.get("expiration"),
        "last_changed": events.get("last changed"),
        "registrar": _registrar(rdap),
        "statuses": [str(s)[:MAX_NAME] for s in rdap.get("status", [])][:10],
        "age_days": (now - registered).days if registered else None,
    }


class RdapClient:
    """RDAP через публичный агрегатор rdap.org: он сам находит сервер нужной зоны."""

    def __init__(self, http: httpx.AsyncClient, timeout: float) -> None:
        self._http = http
        self._timeout = timeout

    async def lookup(self, host: str) -> tuple[str, dict[str, Any]] | None:
        """(домен, ответ) для зарегистрированного домена или None, если RDAP его не знает.

        Какой из родителей хоста зарегистрирован, заранее неизвестно, поэтому пробуем
        кандидатов от полного хоста к более короткому. httpx.HTTPError и неожиданные
        статусы пробрасываются: решает вызывающий.
        """
        for candidate in parent_domains(host)[:RDAP_ATTEMPTS]:
            response = await self._http.get(
                RDAP_URL + quote(candidate, safe=""),
                follow_redirects=True,
                timeout=self._timeout,
                headers={"Accept": "application/rdap+json"},
            )
            if response.status_code == httpx.codes.OK:
                return candidate, response.json()
            if response.status_code not in (httpx.codes.NOT_FOUND, httpx.codes.BAD_REQUEST):
                raise ToolError(f"RDAP ответил {response.status_code}")
        return None


async def lookup_domain(
    host: str, guard: UrlGuard, rdap: RdapClient, now: datetime
) -> dict[str, Any]:
    content: dict[str, Any] = {"host": host, "is_ip": is_ip(host)}
    flags: list[str] = []
    try:
        target = await guard.check_host(host, 443)
        content["dns"] = {"resolves": True, "addresses": list(target.addresses)[:10]}
    except UnresolvableHostError:
        content["dns"] = {"resolves": False, "addresses": []}
        flags.append("Домен не резолвится: сайт отключён или адрес выдуман")
    if content["is_ip"]:
        flags.append("Хост — IP-адрес, RDAP по домену не запрашивался")
    else:
        await _add_rdap(host, rdap, now, content, flags)
    content["flags"] = flags
    return content


async def _add_rdap(
    host: str, rdap: RdapClient, now: datetime, content: dict[str, Any], flags: list[str]
) -> None:
    try:
        found = await rdap.lookup(host)
    # Сбой справочника не должен ронять инструмент: DNS-часть уже собрана
    except (httpx.HTTPError, ToolError, ValueError) as exc:
        content["rdap_error"] = f"RDAP недоступен: {type(exc).__name__}"
        return
    if found is None:
        content["rdap"] = None
        flags.append(
            "Домен не найден в RDAP (для зон вроде .test или внутренних доменов это ожидаемо)"
        )
        return
    domain, data = found
    info = parse_rdap(data, now)
    content["rdap"] = {"domain": domain, **info}
    if info["age_days"] is not None and info["age_days"] < YOUNG_DOMAIN_DAYS:
        flags.append(f"Домен зарегистрирован {info['age_days']} дн. назад: моложе 30 дней")


def domain_info_tool(
    settings: Settings, http: httpx.AsyncClient, guard: UrlGuard, now: Clock = utc_now
) -> Tool:
    rdap = RdapClient(http, settings.agent_fetch_timeout)

    async def handler(args: HostArgs, ctx: ToolContext) -> ToolResult:
        host, _ = parse_host_port(args.url)
        content = await lookup_domain(host, guard, rdap, now())
        age = (content.get("rdap") or {}).get("age_days")
        summary = (
            f"{host}: возраст домена {age} дн."
            if age is not None
            else f"{host}: возраст неизвестен"
        )
        return ToolResult(content=content, summary=f"{summary}, флагов {len(content['flags'])}")

    return Tool(
        name="domain_info",
        description=(
            "Сведения о домене: DNS-адреса и регистрационные данные из RDAP (дата регистрации, "
            "возраст, регистратор, статусы). Вызывай, чтобы понять, давно ли существует домен: "
            "фишинговые домены обычно моложе месяца. Принимает URL или хост. Возвращает флаги: "
            "домен молодой, не найден в RDAP, не резолвится, хост — IP. Сбой RDAP не ошибка: "
            "тогда вернутся только DNS-данные и поле rdap_error."
        ),
        args_model=HostArgs,
        handler=handler,
    )


# --- tls_certificate --------------------------------------------------------


async def fetch_certificate(target: Target, seconds: float) -> dict[str, Any]:  # pragma: no cover
    """Сертификат сервера с обычной проверкой цепочки и имени.

    Подключаемся к уже проверенному гардом адресу, а имя передаём в SNI и проверку:
    так DNS между проверкой и соединением ничего не подменит. Не покрыто юнит-тестами,
    потому что требует настоящего TLS-сервера.
    """
    # Корневые сертификаты из certifi: системного хранилища может не быть (macOS, slim-образ),
    # и тогда любой сертификат выглядел бы недействительным
    context = ssl.create_default_context(cafile=certifi.where())
    async with asyncio.timeout(seconds):
        _, writer = await asyncio.open_connection(
            target.addresses[0], target.port, ssl=context, server_hostname=target.host
        )
    try:
        return writer.get_extra_info("peercert")
    finally:
        writer.close()


def _name(parts: tuple[tuple[tuple[str, str], ...], ...], *keys: str) -> str | None:
    """Первое найденное значение из RDN-структуры getpeercert()."""
    for key in keys:
        for rdn in parts:
            for name, value in rdn:
                if name == key:
                    return value[:MAX_NAME]
    return None


def describe_certificate(cert: dict[str, Any], now: datetime) -> dict[str, Any]:
    not_before = datetime.fromtimestamp(ssl.cert_time_to_seconds(cert["notBefore"]), UTC)
    not_after = datetime.fromtimestamp(ssl.cert_time_to_seconds(cert["notAfter"]), UTC)
    age_days = (now - not_before).days
    return {
        "issuer": _name(cert.get("issuer", ()), "organizationName", "commonName"),
        "subject_cn": _name(cert.get("subject", ()), "commonName"),
        "san": [
            value[:MAX_NAME] for kind, value in cert.get("subjectAltName", ()) if kind == "DNS"
        ][:MAX_SAN],
        "not_before": not_before.isoformat(),
        "not_after": not_after.isoformat(),
        "age_days": age_days,
        "days_left": (not_after - now).days,
        "recently_issued": age_days < FRESH_CERT_DAYS,
    }


async def inspect_tls(
    target: Target, fetch: CertFetcher, seconds: float, now: datetime
) -> dict[str, Any]:
    content: dict[str, Any] = {"host": target.host, "port": target.port}
    try:
        cert = await fetch(target, seconds)
    except ssl.SSLCertVerificationError as exc:
        # Самоподписанный, просроченный или чужое имя: для фишинга это результат
        return {**content, "https_available": True, "valid": False, "reason": exc.verify_message}
    except OSError:
        # Порт закрыт, таймаут или TLS не отвечает: у фишинга HTTPS часто нет вовсе
        return {**content, "https_available": False}
    return {**content, "https_available": True, "valid": True, **describe_certificate(cert, now)}


def tls_certificate_tool(
    settings: Settings,
    guard: UrlGuard,
    fetch: CertFetcher = fetch_certificate,
    now: Clock = utc_now,
) -> Tool:
    async def handler(args: HostArgs, ctx: ToolContext) -> ToolResult:
        host, port = parse_host_port(args.url)
        target = await guard.check_host(host, port or 443)
        content = await inspect_tls(target, fetch, settings.agent_fetch_timeout, now())
        return ToolResult(content=content, summary=f"TLS {host}: {_summary(content)}")

    return Tool(
        name="tls_certificate",
        description=(
            "Проверяет TLS-сертификат сайта по порту 443: кто выдал, на какое имя, когда выпущен "
            "и сколько ещё действует. Вызывай для сайтов, которые просят пароль или платёжные "
            "данные. Сертификат, выпущенный меньше недели назад, — повод для подозрения. "
            "Сертификат, не прошедший проверку (самоподписанный, истёкший, чужое имя), и сайт "
            "без HTTPS возвращаются как результат (valid=false, https_available=false), а не "
            "как ошибка. Принимает URL или хост."
        ),
        args_model=HostArgs,
        handler=handler,
    )


def _summary(content: dict[str, Any]) -> str:
    if not content["https_available"]:
        return "HTTPS недоступен"
    if not content["valid"]:
        return f"сертификат не прошёл проверку ({content['reason']})"
    return f"действителен, выдан {content['issuer']}, {content['age_days']} дн. назад"
