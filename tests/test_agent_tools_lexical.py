"""explain_url_features: те же признаки, что у модели, и красные флаги словами."""

import pytest

from mlops_phishing.agent.tools.base import ToolContext, ToolError
from mlops_phishing.agent.tools.lexical import ExplainArgs, explain_url_features_tool


async def explain(url: str) -> dict:
    tool = explain_url_features_tool()
    result = await tool.handler(ExplainArgs(url=url), ToolContext("s"))
    assert result.ok
    return result.content


async def test_clean_url_has_no_red_flags():
    content = await explain("https://www.example.com/")

    assert content["host"] == "www.example.com"
    assert content["normalized_url"] == "example.com"
    assert content["red_flags"] == []
    assert set(content["features"]) >= {"length", "is_ip", "has_login", "digit_ratio"}


async def test_values_have_readable_types():
    features = (await explain("http://192.168.0.1/login"))["features"]

    assert features["is_ip"] is True
    assert isinstance(features["length"], int)
    assert isinstance(features["digit_ratio"], float)


async def test_suspicious_url_lists_every_matching_flag():
    url = "http://xn--pypal-4ve.secure-login.verify-account.firebaseapp.com/" + "a" * 60

    flags = " | ".join((await explain(url))["red_flags"])

    for expected in ("punycode", "login", "verify", "account", "Бесплатный хостинг"):
        assert expected in flags
    assert "поддомен" in flags
    assert "Дефисы" in flags
    assert "длинный" in flags


async def test_ip_instead_of_domain_is_flagged():
    flags = (await explain("http://203.0.113.7/x"))["red_flags"]

    assert any("IP-адрес" in flag for flag in flags)


async def test_summary_counts_flags_and_empty_host_is_an_error():
    tool = explain_url_features_tool()
    result = await tool.handler(ExplainArgs(url="http://203.0.113.7/login"), ToolContext("s"))

    assert result.summary.startswith("Признаки URL: красных флагов ")
    with pytest.raises(ToolError):
        await tool.handler(ExplainArgs(url="http://"), ToolContext("s"))
