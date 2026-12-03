"""Защита от SSRF: адреса, схемы, редиректы на внутренние сервисы и нормализация хостов."""

import socket

import pytest

from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import (
    UnresolvableHostError,
    UrlGuard,
    is_public_address,
    normalize_host,
    parent_domains,
    parse_allowed_hosts,
    resolve_host,
)

from .agent_fakes import make_guard

PUBLIC = "93.184.216.34"


@pytest.mark.parametrize(
    ("value", "host"),
    [
        ("HTTP://Login.Evil.TEST:8080/a?b=1#c", "login.evil.test"),
        ("evil.test", "evil.test"),
        ("evil.test:443/path", "evil.test"),
        ("user:pass@evil.test/x", "evil.test"),
        ("https://evil.test./", "evil.test"),
        ("http://xn--80ak6aa92e.com/", "xn--80ak6aa92e.com"),
        ("http://[::1]:8000/x", "::1"),
        ("http://127.0.0.1", "127.0.0.1"),
        ("  evil.test  ", "evil.test"),
    ],
)
def test_normalize_host(value, host):
    assert normalize_host(value) == host


@pytest.mark.parametrize(
    "value", ["", "   ", "http://", "http:///path", "a b.test", "http://[::1", "evil.test:99999"]
)
def test_normalize_host_rejects_impossible_input(value):
    with pytest.raises(ToolError):
        normalize_host(value)


def test_parent_domains_go_from_specific_to_general():
    assert parent_domains("a.login.evil.test") == [
        "a.login.evil.test",
        "login.evil.test",
        "evil.test",
    ]
    assert parent_domains("evil.test") == ["evil.test"]
    assert parent_domains("localhost") == ["localhost"]
    assert parent_domains("10.0.0.1") == ["10.0.0.1"]


def test_allowed_hosts_are_parsed_from_comma_separated_setting():
    assert parse_allowed_hosts(" Phish.Demo ,, mock-bank ") == {"phish.demo", "mock-bank"}
    assert parse_allowed_hosts("") == frozenset()


@pytest.mark.parametrize(
    ("address", "public"),
    [
        (PUBLIC, True),
        ("2606:2800:220:1:248:1893:25c8:1946", True),
        ("10.0.0.5", False),
        ("172.18.0.3", False),
        ("192.168.1.1", False),
        ("127.0.0.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),  # noqa: S104 — проверяем, что такой адрес запрещён
        ("224.0.0.1", False),
        ("::1", False),
        ("fe80::1%eth0", False),
        ("fc00::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:10.0.0.1", False),
        ("::ffff:93.184.216.34", True),
    ],
)
def test_public_address_check(address, public):
    assert is_public_address(address) is public


async def test_public_host_is_allowed_and_target_has_port_and_addresses():
    target = await make_guard({"evil.test": [PUBLIC]}).check("https://evil.test/login")

    assert (target.scheme, target.host, target.port, target.addresses) == (
        "https",
        "evil.test",
        443,
        (PUBLIC,),
    )


async def test_default_ports_follow_the_scheme_and_explicit_port_wins():
    guard = make_guard({"evil.test": [PUBLIC]})

    assert (await guard.check("http://evil.test")).port == 80
    assert (await guard.check("http://evil.test:8080")).port == 8080


@pytest.mark.parametrize(
    "address", ["10.0.0.5", "127.0.0.1", "::1", "::ffff:127.0.0.1", "169.254.169.254"]
)
async def test_host_resolving_to_internal_address_is_denied(address):
    with pytest.raises(ToolError, match="внутренней сети"):
        await make_guard({"rabbitmq": [address]}).check("http://rabbitmq:15672")


async def test_one_internal_address_among_public_ones_is_enough_to_deny():
    guard = make_guard({"mixed.test": [PUBLIC, "10.0.0.5"]})

    with pytest.raises(ToolError, match="внутренней сети"):
        await guard.check("http://mixed.test")


async def test_ip_literal_is_checked_without_resolver():
    guard = make_guard()

    with pytest.raises(ToolError, match="внутренней сети"):
        await guard.check("http://169.254.169.254/latest/meta-data")
    assert (await guard.check(f"http://{PUBLIC}/")).addresses == (PUBLIC,)


async def test_error_does_not_reveal_the_internal_address():
    with pytest.raises(ToolError) as caught:
        await make_guard({"db": ["10.1.2.3"]}).check("http://db")

    assert "10.1.2.3" not in str(caught.value)


async def test_allowed_private_host_passes():
    guard = make_guard({"phish.demo": ["172.20.0.9"]}, allowed=("phish.demo",))

    target = await guard.check("http://phish.demo/login")

    assert target.addresses == ("172.20.0.9",)


async def test_allowance_is_per_host():
    guard = make_guard({"phish.demo": ["172.20.0.9"], "rabbitmq": ["172.20.0.2"]}, ("phish.demo",))

    with pytest.raises(ToolError, match="внутренней сети"):
        await guard.check("http://rabbitmq:15672")


@pytest.mark.parametrize(
    "url", ["ftp://evil.test/x", "file:///etc/passwd", "evil.test/login", "javascript:alert(1)"]
)
async def test_only_http_and_https_schemes_are_allowed(url):
    with pytest.raises(ToolError, match="http"):
        await make_guard({"evil.test": [PUBLIC]}).check(url)


async def test_url_without_host_is_denied():
    with pytest.raises(ToolError):
        await make_guard().check("http:///path")


async def test_unresolvable_host_is_a_distinct_tool_error():
    with pytest.raises(UnresolvableHostError, match="не резолвится"):
        await make_guard().check("http://gone.test")


async def test_resolver_timeout_and_empty_answer_mean_unresolvable():
    async def hanging(host: str, port: int) -> list[str]:
        raise TimeoutError

    async def empty(host: str, port: int) -> list[str]:
        return []

    for resolver in (hanging, empty):
        with pytest.raises(UnresolvableHostError):
            await UrlGuard((), resolver).check("http://evil.test")


async def test_default_resolver_returns_unique_addresses():
    assert await resolve_host("127.0.0.1", 80) == ["127.0.0.1"]


async def test_default_resolver_raises_oserror_for_unknown_host():
    with pytest.raises(socket.gaierror):
        await resolve_host("no-such-host.invalid", 80)
