"""Сборка агента: все части соединяются, без ключа и без базы поведение предсказуемо."""

import logging

import pytest
from pydantic import SecretStr

from mlops_phishing.agent import cli
from mlops_phishing.agent.factory import open_runtime
from mlops_phishing.agent.investigator import Investigator
from mlops_phishing.agent.llm import LLMNotConfiguredError
from mlops_phishing.agent.quickcheck import QuickCheck
from mlops_phishing.config import Settings
from mlops_phishing.telemetry import Telemetry

from .conftest import DEAD_DATABASE_URL

TOOLS = {
    "score_url",
    "explain_url_features",
    "domain_popularity",
    "domain_info",
    "tls_certificate",
    "inspect_page",
    "check_history",
    "add_to_blocklist",
    "remove_from_blocklist",
    "save_report",
}


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "llm_api_key": SecretStr("test-key"),
        "database_url": DEAD_DATABASE_URL,
        "health_check_timeout": 0.5,
    }
    return Settings(**(values | overrides))


async def test_runtime_without_llm_key_fails_before_opening_resources() -> None:
    with pytest.raises(LLMNotConfiguredError, match="LLM_API_KEY"):
        await open_runtime(make_settings(llm_api_key=SecretStr("")))


async def test_runtime_starts_without_database(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    runtime = await open_runtime(make_settings())

    try:
        assert isinstance(runtime.agent, Investigator)
        assert isinstance(runtime.quick, QuickCheck)
        assert runtime.screenshotter is not None
        # База недоступна — это предупреждение, а не отказ стартовать
        assert "Таблицы агента не проверены" in caplog.text
        assert "инструментов 10" in caplog.text
    finally:
        await runtime.aclose()


async def test_runtime_registers_all_tools_and_respects_screenshot_switch() -> None:
    runtime = await open_runtime(make_settings(agent_screenshots=False))

    try:
        assert runtime.screenshotter is None
        assert isinstance(runtime.agent, Investigator)
        assert set(runtime.agent.tool_names) == TOOLS
    finally:
        await runtime.aclose()


def test_cli_main_reports_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(llm_api_key=SecretStr("")))
    monkeypatch.setattr(cli, "setup_logging", lambda *args: None)
    monkeypatch.setattr(cli, "setup_telemetry", lambda service: Telemetry())

    with pytest.raises(SystemExit, match="LLM_API_KEY"):
        cli.main()
