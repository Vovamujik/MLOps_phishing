"""Блок-лист, отчёт и история хоста: инструменты поверх хранилища в памяти."""

import json
from datetime import UTC, datetime

import asyncpg
import pytest

from mlops_phishing.agent.tools.actions import (
    BlockArgs,
    ReportArgs,
    UnblockArgs,
    block_tools,
    collect_evidence,
    save_report_tool,
)
from mlops_phishing.agent.tools.base import EvidenceItem, ToolContext, ToolError
from mlops_phishing.agent.tools.history import HistoryArgs, check_history_tool
from mlops_phishing.agent.types import HostHistory, Verdict

from .agent_fakes import NOW, MemoryStore


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


def tools(store: MemoryStore):
    add, remove = block_tools(store)
    return add, remove


async def test_blocklist_tools_require_confirmation_and_describe_the_action(store):
    add, remove = tools(store)

    assert add.requires_confirmation and remove.requires_confirmation
    args = BlockArgs(host="https://Evil.test/login", reason="Форма пароля уходит на чужой хост")
    assert add.action_summary(args) == (
        "Добавить evil.test в блок-лист. Причина: Форма пароля уходит на чужой хост"
    )
    assert remove.action_summary(UnblockArgs(host="evil.test")) == "Убрать evil.test из блок-листа"
    # Мусорный хост в вопросе человеку не роняет описание
    assert "кривой хост" in remove.action_summary(UnblockArgs(host="кривой хост"))


async def test_add_normalizes_host_and_records_the_session_as_author(store):
    add, _ = tools(store)

    result = await add.handler(
        BlockArgs(host="HTTPS://Evil.TEST:8443/x", reason="Фишинг под PayPal"), ToolContext("abc")
    )

    assert result.content == {"host": "evil.test", "blocked": True, "reason": "Фишинг под PayPal"}
    assert store.blocklist["evil.test"].added_by == "agent:abc"
    assert result.summary == "evil.test добавлен в блок-лист"


@pytest.mark.parametrize("host", ["com", "localhost"])
async def test_a_whole_zone_cannot_be_blocked(store, host):
    add, _ = tools(store)

    with pytest.raises(ToolError, match="не домен"):
        await add.handler(BlockArgs(host=host, reason="слишком широко"), ToolContext("s"))


async def test_ip_address_can_be_blocked(store):
    add, _ = tools(store)

    result = await add.handler(
        BlockArgs(host="203.0.113.7", reason="Фишинг по IP"), ToolContext("s")
    )

    assert result.content["host"] == "203.0.113.7"


async def test_remove_reports_whether_the_entry_existed(store):
    add, remove = tools(store)
    await add.handler(BlockArgs(host="evil.test", reason="Фишинг под PayPal"), ToolContext("s"))

    first = await remove.handler(UnblockArgs(host="http://evil.test/"), ToolContext("s"))
    second = await remove.handler(UnblockArgs(host="evil.test"), ToolContext("s"))

    assert first.content == {"host": "evil.test", "removed": True}
    assert second.content == {"host": "evil.test", "removed": False}
    assert second.summary == "evil.test не было в блок-листе"


async def test_store_failure_is_a_tool_error_without_internal_details(store):
    add, remove = tools(store)
    store.error = OSError("postgres://user:secret@db/internal")

    for tool, args in (
        (add, BlockArgs(host="evil.test", reason="Фишинг под PayPal")),
        (remove, UnblockArgs(host="evil.test")),
    ):
        with pytest.raises(ToolError, match="недоступна") as caught:
            await tool.handler(args, ToolContext("s"))
        assert "secret" not in str(caught.value)


# --- save_report ------------------------------------------------------------


def report_args(**changes) -> ReportArgs:
    values = {
        "url": "https://login.evil.test/signin",
        "verdict": Verdict.PHISHING,
        "confidence": 0.93,
        "summary": "Страница копирует PayPal и шлёт пароль на другой хост.",
    }
    return ReportArgs(**{**values, **changes})


def evidence(tool: str = "score_url", payload: str = "x") -> EvidenceItem:
    return EvidenceItem(tool, {"url": "u"}, {"data": payload})


async def test_report_carries_evidence_and_screenshot_of_the_url_host(store):
    ctx = ToolContext(
        "s",
        artifacts={"screenshot:login.evil.test": b"png", "screenshot:other.test": b"other"},
        evidence=[evidence("score_url"), evidence("inspect_page")],
    )

    result = await save_report_tool(store).handler(report_args(), ctx)

    report_id = result.content["report_id"]
    assert result.content["path"] == f"/api/v1/agent/reports/{report_id}"
    assert result.content["has_screenshot"] is True
    assert result.content["evidence_items"] == 2
    saved, screenshot = store.reports[report_id]
    assert screenshot == b"png"
    assert saved.host == "login.evil.test"
    assert saved.verdict is Verdict.PHISHING
    assert [item["tool"] for item in saved.evidence] == ["score_url", "inspect_page"]
    assert saved.evidence[0] == {
        "tool": "score_url",
        "arguments": {"url": "u"},
        "result": {"data": "x"},
    }
    assert result.summary == "Отчёт сохранён: phishing (0.93), login.evil.test"


async def test_report_without_screenshot_or_evidence_is_still_saved(store):
    result = await save_report_tool(store).handler(report_args(), ToolContext("s"))

    assert result.content["has_screenshot"] is False
    assert result.content["evidence_items"] == 0


async def test_report_requires_a_confident_verdict_in_range():
    with pytest.raises(ValueError, match="confidence"):
        report_args(confidence=1.5)
    with pytest.raises(ValueError, match="verdict"):
        report_args(verdict="dangerous")


async def test_report_store_failure_is_a_tool_error(store):
    store.error = asyncpg.PostgresError()

    with pytest.raises(ToolError, match="недоступна"):
        await save_report_tool(store).handler(report_args(), ToolContext("s"))


def test_evidence_is_capped_by_total_size():
    items = [evidence(payload="a" * 400) for _ in range(10)]

    collected = collect_evidence(items, limit=1500)

    assert len(collected) == 4
    assert collected[-1] == {"note": "Доказательства обрезаны: пропущено 7"}
    assert len(json.dumps(collected[:-1]).encode()) <= 1500
    assert (
        collect_evidence(items[:2], limit=1500)
        == [{"tool": "score_url", "arguments": {"url": "u"}, "result": {"data": "a" * 400}}] * 2
    )


# --- check_history ----------------------------------------------------------


async def test_history_of_unknown_host_is_empty(store):
    result = await check_history_tool(store).handler(
        HistoryArgs(url="http://new.test/x"), ToolContext("s")
    )

    assert result.content == {
        "host": "new.test",
        "blocklist": {"blocked": False},
        "history": {
            "checks": 0,
            "phishing_verdicts": 0,
            "last_probability": None,
            "last_checked_at": None,
        },
    }
    assert "не в блок-листе" in result.summary


async def test_history_shows_blocklist_entry_of_parent_domain_and_past_checks(store):
    add, _ = tools(store)
    await add.handler(BlockArgs(host="evil.test", reason="Фишинг под PayPal"), ToolContext("abc"))
    store.history["login.evil.test"] = HostHistory(
        host="login.evil.test",
        checks=3,
        phishing_verdicts=2,
        last_probability=0.97,
        last_checked_at=datetime(2026, 12, 1, tzinfo=UTC),
    )

    result = await check_history_tool(store).handler(
        HistoryArgs(url="https://login.evil.test/x"), ToolContext("s")
    )

    assert result.content["blocklist"] == {
        "blocked": True,
        "matched_host": "evil.test",
        "reason": "Фишинг под PayPal",
        "added_by": "agent:abc",
        "added_at": NOW.isoformat(),
    }
    assert result.content["history"] == {
        "checks": 3,
        "phishing_verdicts": 2,
        "last_probability": 0.97,
        "last_checked_at": "2026-12-01T00:00:00+00:00",
    }
    assert result.summary == "login.evil.test: в блок-листе, проверок 3, из них фишинг 2"


async def test_history_database_failure_is_a_tool_error(store):
    store.error = TimeoutError()

    with pytest.raises(ToolError, match="База данных агента недоступна"):
        await check_history_tool(store).handler(HistoryArgs(url="evil.test"), ToolContext("s"))
