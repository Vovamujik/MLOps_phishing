"""domain_info и tls_certificate: RDAP на MockTransport, сертификат — подменной функцией."""

import ssl
from datetime import UTC, datetime

import httpx
import pytest

from mlops_phishing.agent.tools.base import ToolContext, ToolError
from mlops_phishing.agent.tools.guard import Target
from mlops_phishing.agent.tools.network import (
    HostArgs,
    describe_certificate,
    domain_info_tool,
    tls_certificate_tool,
    utc_now,
)
from mlops_phishing.config import Settings

from .agent_fakes import NOW, make_guard

PUBLIC = "93.184.216.34"
SETTINGS = Settings()


def rdap_body(registered: str = "2020-01-15T00:00:00Z") -> dict:
    return {
        "events": [
            {"eventAction": "registration", "eventDate": registered},
            {"eventAction": "expiration", "eventDate": "2030-01-15T00:00:00Z"},
            {"eventAction": "last changed", "eventDate": "2025-06-01T10:00:00Z"},
        ],
        "status": ["client transfer prohibited"],
        "entities": [
            {"roles": ["abuse"], "vcardArray": ["vcard", [["fn", {}, "text", "Abuse Desk"]]]},
            {
                "roles": ["registrar"],
                "vcardArray": [
                    "vcard",
                    [["version", {}, "text", "4.0"], ["fn", {}, "text", "NameCheap"]],
                ],
            },
        ],
    }


async def domain_info(handler, url="https://login.evil.test/x", table=None, guard=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    guard = guard or make_guard(table if table is not None else {"login.evil.test": [PUBLIC]})
    tool = domain_info_tool(SETTINGS, http, guard, now=lambda: NOW)
    return await tool.handler(HostArgs(url=url), ToolContext("s"))


async def test_registered_parent_domain_is_found_after_the_full_host_is_not():
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json=rdap_body()) if len(asked) == 2 else httpx.Response(404)

    result = await domain_info(handler)

    assert asked == ["login.evil.test", "evil.test"]
    assert result.content["dns"] == {"resolves": True, "addresses": [PUBLIC]}
    rdap = result.content["rdap"]
    assert rdap["domain"] == "evil.test"
    assert rdap["registered"] == "2020-01-15T00:00:00Z"
    assert rdap["expires"] == "2030-01-15T00:00:00Z"
    assert rdap["last_changed"] == "2025-06-01T10:00:00Z"
    assert rdap["registrar"] == "NameCheap"
    assert rdap["statuses"] == ["client transfer prohibited"]
    assert rdap["age_days"] == (NOW - datetime(2020, 1, 15, tzinfo=UTC)).days
    assert result.content["flags"] == []
    assert "возраст домена" in result.summary


async def test_young_domain_is_flagged():
    result = await domain_info(
        lambda r: httpx.Response(200, json=rdap_body("2026-11-25T00:00:00Z"))
    )

    assert result.content["rdap"]["age_days"] == 8
    assert any("моложе 30 дней" in flag for flag in result.content["flags"])


async def test_rdap_candidates_are_capped_at_four_attempts():
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(404)

    host = "a.b.c.d.e.test"
    result = await domain_info(handler, f"http://{host}", {host: [PUBLIC]})

    assert len(asked) == 4
    assert result.content["rdap"] is None
    assert any("не найден в RDAP" in flag and ".test" in flag for flag in result.content["flags"])


async def test_rdap_failure_is_not_a_tool_error():
    for response in (httpx.Response(503), httpx.Response(200, text="not json")):
        result = await domain_info(lambda r, response=response: response)

        assert result.ok
        assert "rdap_error" in result.content
        assert result.content["dns"]["resolves"] is True


async def test_rdap_timeout_keeps_the_dns_part():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    result = await domain_info(handler)

    assert result.content["rdap_error"] == "RDAP недоступен: ReadTimeout"
    assert result.content["dns"]["resolves"] is True


async def test_ip_host_gets_no_rdap_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("RDAP для IP не запрашивается")

    result = await domain_info(handler, f"http://{PUBLIC}/", {})

    assert result.content["is_ip"] is True
    assert result.content["dns"]["addresses"] == [PUBLIC]
    assert any("IP-адрес" in flag for flag in result.content["flags"])


async def test_unresolvable_domain_is_a_fact_not_an_error():
    result = await domain_info(lambda r: httpx.Response(404), table={})

    assert result.ok
    assert result.content["dns"] == {"resolves": False, "addresses": []}
    assert any("не резолвится" in flag for flag in result.content["flags"])


async def test_internal_address_is_denied():
    with pytest.raises(ToolError, match="внутренней сети"):
        await domain_info(
            lambda r: httpx.Response(404), "http://rabbitmq", {"rabbitmq": ["10.0.0.2"]}
        )


async def test_registered_date_without_timezone_and_garbage_date_are_handled():
    naive = rdap_body("2026-12-01T00:00:00")
    garbage = rdap_body("вчера")

    assert (await domain_info(lambda r: httpx.Response(200, json=naive))).content["rdap"][
        "age_days"
    ] == 2
    assert (await domain_info(lambda r: httpx.Response(200, json=garbage))).content["rdap"][
        "age_days"
    ] is None


async def test_rdap_answer_without_registrar_is_fine():
    result = await domain_info(lambda r: httpx.Response(200, json={"events": []}))

    assert result.content["rdap"]["registrar"] is None
    assert result.content["rdap"]["age_days"] is None
    assert "возраст неизвестен" in result.summary


# --- tls_certificate --------------------------------------------------------


def cert(not_before="Nov 20 00:00:00 2026 GMT", not_after="Feb 18 00:00:00 2027 GMT") -> dict:
    return {
        "subject": ((("commonName", "login.evil.test"),),),
        "issuer": (
            (("countryName", "US"),),
            (("organizationName", "Let's Encrypt"),),
            (("commonName", "R11"),),
        ),
        "notBefore": not_before,
        "notAfter": not_after,
        "subjectAltName": (
            *(("DNS", f"h{i}.evil.test") for i in range(12)),
            ("IP Address", "1.1.1.1"),
        ),
    }


async def tls(fetch, url="https://login.evil.test"):
    guard = make_guard({"login.evil.test": [PUBLIC]})
    tool = tls_certificate_tool(SETTINGS, guard, fetch=fetch, now=lambda: NOW)
    return await tool.handler(HostArgs(url=url), ToolContext("s"))


async def test_valid_certificate_is_described():
    async def fetch(target: Target, seconds: float) -> dict:
        assert (target.host, target.port, target.addresses) == ("login.evil.test", 443, (PUBLIC,))
        assert seconds == SETTINGS.agent_fetch_timeout
        return cert()

    content = (await tls(fetch)).content

    assert content["https_available"] is True
    assert content["valid"] is True
    assert content["issuer"] == "Let's Encrypt"
    assert content["subject_cn"] == "login.evil.test"
    assert len(content["san"]) == 10
    assert content["not_before"].startswith("2026-11-20")
    assert content["age_days"] == 13
    assert content["days_left"] == 76
    assert content["recently_issued"] is False


async def test_certificate_issued_a_few_days_ago_is_flagged_as_fresh():
    async def fetch(target: Target, seconds: float) -> dict:
        return cert(not_before="Dec  1 00:00:00 2026 GMT")

    result = await tls(fetch)

    assert result.content["recently_issued"] is True
    assert "действителен" in result.summary


async def test_failed_verification_is_a_result_with_reason():
    async def fetch(target: Target, seconds: float) -> dict:
        exc = ssl.SSLCertVerificationError(1, "certificate verify failed")
        exc.verify_message = "self-signed certificate"
        raise exc

    result = await tls(fetch)

    assert result.ok
    assert result.content["valid"] is False
    assert result.content["https_available"] is True
    assert result.content["reason"] == "self-signed certificate"
    assert "не прошёл проверку" in result.summary


@pytest.mark.parametrize(
    "error", [ConnectionRefusedError(), TimeoutError(), ssl.SSLError("wrong version")]
)
async def test_missing_https_is_a_result_not_an_error(error):
    async def fetch(target: Target, seconds: float) -> dict:
        raise error

    result = await tls(fetch)

    assert result.ok
    assert result.content["https_available"] is False
    assert "valid" not in result.content
    assert result.summary.endswith("HTTPS недоступен")


async def test_port_from_url_is_used():
    ports: list[int] = []

    async def fetch(target: Target, seconds: float) -> dict:
        ports.append(target.port)
        return cert()

    await tls(fetch, "https://login.evil.test:8443/x")

    assert ports == [8443]


async def test_tls_to_internal_address_is_denied():
    async def fetch(target: Target, seconds: float) -> dict:
        raise AssertionError("к внутреннему адресу не подключаемся")

    guard = make_guard({"db.internal": ["10.0.0.9"]})
    tool = tls_certificate_tool(SETTINGS, guard, fetch=fetch)

    with pytest.raises(ToolError, match="внутренней сети"):
        await tool.handler(HostArgs(url="db.internal"), ToolContext("s"))


def test_certificate_names_fall_back_to_common_name_and_tolerate_gaps():
    only_cn = cert() | {"issuer": ((("commonName", "Private CA"),),), "subject": ()}

    described = describe_certificate(only_cn, NOW)

    assert described["issuer"] == "Private CA"
    assert described["subject_cn"] is None


def test_default_clock_is_utc_now():
    assert abs((utc_now() - datetime.now(UTC)).total_seconds()) < 5
