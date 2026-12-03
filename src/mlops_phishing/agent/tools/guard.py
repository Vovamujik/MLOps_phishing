"""Защита от SSRF и нормализация хостов.

Проверяемый URL задаёт пользователь, а агент живёт внутри сети docker compose рядом с
Postgres, RabbitMQ и MLflow. Без проверки просьба «проверь http://rabbitmq:15672» заставила
бы агента ходить по внутренним сервисам. UrlGuard резолвит хост и отказывает, если хоть один
адрес не глобальный. Проверка вызывается на каждом переходе (редирект, запрос браузера).

Ограничение: между проверкой и соединением DNS может ответить иначе (DNS rebinding: первый
ответ публичный, второй — 127.0.0.1). Полная защита — сетевая изоляция контейнера агента
(egress только наружу), здесь — проверка перед каждым переходом, а TLS-инструмент
дополнительно подключается к уже проверенному адресу.
"""

import asyncio
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from mlops_phishing.agent.tools.base import ToolError

SCHEMES = {"http": 80, "https": 443}
RESOLVE_TIMEOUT = 5.0
# Метки из букв (в том числе юникода: IDN как есть), цифр, дефиса и подчёркивания
_HOST = re.compile(r"[\w-]+(?:\.[\w-]+)*")

# Принимает хост и порт, возвращает адреса; бросает OSError, если хост не резолвится
Resolver = Callable[[str, int], Awaitable[Sequence[str]]]


class UnresolvableHostError(ToolError):
    """Хост не резолвится. Для domain_info это факт про домен, а не поломка инструмента."""


@dataclass(frozen=True)
class Target:
    """Проверенная цель: хост, порт и адреса, которые вернул резолвер."""

    scheme: str
    host: str
    port: int
    addresses: tuple[str, ...]


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def parse_host_port(value: str) -> tuple[str, int | None]:
    """Хост (нижний регистр, без схемы, логина, пути) и порт из URL или голого хоста."""
    text = value.strip()
    if not text:
        raise ToolError("Пустой адрес")
    if "://" not in text:
        # Без «//» urlsplit принял бы «evil.test:80» за схему «evil.test»
        text = "//" + text
    try:
        parts = urlsplit(text)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise ToolError("Некорректный адрес") from exc
    host = (host or "").rstrip(".")
    if not host:
        raise ToolError("В адресе нет хоста")
    if len(host) > 253 or not (is_ip(host) or _HOST.fullmatch(host)):
        raise ToolError(f"Некорректный хост: {host[:60]!r}")
    return host, port


def normalize_host(url_or_host: str) -> str:
    """Хост из URL или голого хоста: нижний регистр, без схемы, логина, порта и пути.

    IDN остаётся как есть: punycode-форму (xn--) модель и пользователь видят в URL.
    """
    return parse_host_port(url_or_host)[0]


def parent_domains(host: str) -> list[str]:
    """Хост и его родительские домены от длинного к короткому, пока меток не меньше двух.

    login.evil.test → [login.evil.test, evil.test]. У IP родителей нет.
    """
    if is_ip(host):
        return [host]
    labels = host.split(".")
    return [".".join(labels[i:]) for i in range(max(len(labels) - 1, 1))]


def is_public_address(address: str) -> bool:
    """Глобальный адрес: не частный, не loopback, не link-local, не multicast и т.д."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # без зоны IPv6 (fe80::1%eth0)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped  # ::ffff:127.0.0.1 — это тот же loopback
    # is_global у multicast в Python True, а ходить на групповой адрес незачем
    return ip.is_global and not ip.is_multicast


async def resolve_host(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(info[4][0] for info in infos))


def parse_allowed_hosts(value: str) -> frozenset[str]:
    """Хосты из настройки agent_allowed_private_hosts (через запятую)."""
    return frozenset(item.strip().lower() for item in value.split(",") if item.strip())


class UrlGuard:
    """Решает, можно ли агенту ходить на адрес."""

    def __init__(
        self, allowed_private_hosts: Iterable[str] = (), resolver: Resolver = resolve_host
    ) -> None:
        self._allowed = frozenset(allowed_private_hosts)
        self._resolver = resolver

    async def check(self, url: str) -> Target:
        """Проверить URL: схема http/https, хост резолвится и открыт для агента."""
        scheme = urlsplit(url.strip()).scheme.lower() if "://" in url else ""
        if scheme not in SCHEMES:
            raise ToolError("Разрешены только адреса http:// и https://")
        host, port = parse_host_port(url)
        return await self.check_host(host, port or SCHEMES[scheme], scheme)

    async def check_host(self, host: str, port: int, scheme: str = "https") -> Target:
        """Проверить хост (уже нормализованный) и порт."""
        addresses = await self._addresses(host, port)
        if host not in self._allowed and not all(is_public_address(a) for a in addresses):
            # Одного частного адреса достаточно: соединение может пойти именно на него
            raise ToolError(f"{host}: адрес во внутренней сети, проверка запрещена")
        return Target(scheme=scheme, host=host, port=port, addresses=tuple(addresses))

    async def _addresses(self, host: str, port: int) -> list[str]:
        if is_ip(host):
            return [host]
        try:
            async with asyncio.timeout(RESOLVE_TIMEOUT):
                addresses = list(await self._resolver(host, port))
        except (OSError, TimeoutError) as exc:
            raise UnresolvableHostError(f"{host}: адрес не резолвится") from exc
        if not addresses:
            raise UnresolvableHostError(f"{host}: адрес не резолвится")
        return addresses
