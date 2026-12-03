"""PostgresAgentStore без базы: параметры запросов и разбор строк (SQL — в integration)."""

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import asyncpg

from mlops_phishing.agent.store import SCHEMA, PostgresAgentStore
from mlops_phishing.agent.types import NewReport, Verdict

NOW = datetime(2026, 12, 3, tzinfo=UTC)
REPORT_ID = uuid.uuid4()


class FakePool:
    """Пул, который запоминает запросы и отвечает заготовленными строками."""

    def __init__(self, row: Any = None, rows: list[Any] | None = None, error=None) -> None:
        self.row = row
        self.rows = rows or []
        self.error = error
        self.calls: list[tuple[str, str, tuple]] = []
        self.status = "DELETE 1"

    async def _record(self, kind: str, query: str, args: tuple) -> None:
        self.calls.append((kind, query, args))
        if self.error is not None:
            raise self.error

    async def execute(self, query: str, *args: Any) -> str:
        await self._record("execute", query, args)
        return self.status

    async def fetchrow(self, query: str, *args: Any) -> Any:
        await self._record("fetchrow", query, args)
        return self.row

    async def fetch(self, query: str, *args: Any) -> list[Any]:
        await self._record("fetch", query, args)
        return self.rows

    async def fetchval(self, query: str, *args: Any) -> Any:
        await self._record("fetchval", query, args)
        return self.row


def store(pool: FakePool) -> PostgresAgentStore:
    return PostgresAgentStore(pool)  # type: ignore[arg-type]


def report_row(**changes) -> dict:
    row = {
        "report_id": REPORT_ID,
        "created_at": NOW,
        "url": "http://evil.test/",
        "host": "evil.test",
        "verdict": "phishing",
        "confidence": 0.9,
        "summary": "Текст",
        "has_screenshot": True,
        "evidence": json.dumps([{"tool": "score_url"}]),
    }
    return row | changes


async def test_ensure_schema_creates_both_tables():
    pool = FakePool()

    await store(pool).ensure_schema()

    assert pool.calls == [("execute", SCHEMA, ())]
    assert "agent_blocklist" in SCHEMA and "agent_reports" in SCHEMA


async def test_host_history_is_built_from_the_aggregate_row():
    row = {"checks": 3, "phishing_verdicts": 2, "last_probability": 0.9, "last_checked_at": NOW}
    pool = FakePool(row=row)

    history = await store(pool).host_history("evil.test")

    assert (history.host, history.checks, history.phishing_verdicts) == ("evil.test", 3, 2)
    assert (history.last_probability, history.last_checked_at) == (0.9, NOW)
    # Хост идёт параметром, а не в тексте запроса
    assert pool.calls[0][2][0] == "evil.test"
    assert "evil.test" not in pool.calls[0][1]


async def test_missing_tasks_table_means_empty_history():
    pool = FakePool(error=asyncpg.UndefinedTableError())

    history = await store(pool).host_history("evil.test")

    assert (history.host, history.checks, history.last_probability) == ("evil.test", 0, None)


async def test_no_row_means_empty_history():
    assert (await store(FakePool()).host_history("evil.test")).checks == 0


async def test_blocklist_lookup_asks_for_the_host_and_its_parent_domains():
    row = {"host": "evil.test", "reason": "r", "added_by": "agent:s", "added_at": NOW}
    pool = FakePool(row=row)

    entry = await store(pool).blocklist_get("login.evil.test")

    assert pool.calls[0][2] == (["login.evil.test", "evil.test"],)
    assert entry is not None and entry.host == "evil.test"
    assert await store(FakePool()).blocklist_get("clean.test") is None


async def test_blocklist_add_is_an_upsert_with_parameters():
    row = {"host": "evil.test", "reason": "r", "added_by": "agent:s", "added_at": NOW}
    pool = FakePool(row=row)

    entry = await store(pool).blocklist_add("evil.test", "r", "agent:s")

    assert "ON CONFLICT (host) DO UPDATE" in pool.calls[0][1]
    assert pool.calls[0][2] == ("evil.test", "r", "agent:s")
    assert entry.added_by == "agent:s"


async def test_blocklist_remove_tells_whether_the_entry_existed():
    pool = FakePool()
    assert await store(pool).blocklist_remove("evil.test") is True
    pool.status = "DELETE 0"
    assert await store(pool).blocklist_remove("evil.test") is False


async def test_lists_are_limited():
    pool = FakePool(rows=[])

    await store(pool).blocklist_list(10_000)
    await store(pool).blocklist_list(0)
    await store(pool).list_reports(10_000)

    assert [call[2] for call in pool.calls] == [(100,), (1,), (100,)]


async def test_save_report_sends_json_evidence_and_enum_value():
    pool = FakePool(row=report_row())
    new = NewReport(
        url="http://evil.test/",
        host="evil.test",
        verdict=Verdict.PHISHING,
        confidence=0.9,
        summary="Текст",
        evidence=[{"tool": "score_url", "result": {"p": 0.9}, "when": NOW}],
    )

    saved = await store(pool).save_report(new, b"png")

    args = pool.calls[0][2]
    assert isinstance(args[0], uuid.UUID)
    assert args[1:6] == ("http://evil.test/", "evil.test", "phishing", 0.9, "Текст")
    assert json.loads(args[6])[0]["result"] == {"p": 0.9}  # datetime сериализован, не упал
    assert args[7] == b"png"
    assert saved.report_id == str(REPORT_ID)
    assert saved.has_screenshot is True
    assert saved.evidence == new.evidence


async def test_get_report_parses_evidence_and_rejects_bad_ids():
    pool = FakePool(row=report_row())

    report = await store(pool).get_report(str(REPORT_ID))

    assert report is not None
    assert report.evidence == [{"tool": "score_url"}]
    assert report.verdict is Verdict.PHISHING
    assert await store(pool).get_report("не-uuid") is None
    assert len(pool.calls) == 1
    assert await store(FakePool()).get_report(str(REPORT_ID)) is None
    nullable = FakePool(row=report_row(evidence=None))
    assert (await store(nullable).get_report(str(REPORT_ID))).evidence == []


async def test_report_screenshot():
    pool = FakePool(row=b"png")

    assert await store(pool).report_screenshot(str(REPORT_ID)) == b"png"
    assert await store(pool).report_screenshot("не-uuid") is None


async def test_report_list_is_light():
    pool = FakePool(rows=[report_row()])

    reports = await store(pool).list_reports(5)

    assert reports[0].evidence == []
    assert "evidence" not in pool.calls[0][1]
    assert "screenshot IS NOT NULL" in pool.calls[0][1]
