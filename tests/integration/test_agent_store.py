"""Хранилище агента на настоящем Postgres: upsert, родительские домены, история из tasks.

SQL (регулярное выражение хоста, ANY по родителям, jsonb, bytea) заглушкой не проверить.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import asyncpg
import pytest

from mlops_phishing import tasks_repo
from mlops_phishing.agent.store import PostgresAgentStore
from mlops_phishing.agent.types import NewReport, Verdict
from mlops_phishing.tasks_repo import TaskResult

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


@pytest.fixture
async def pool(postgres_dsn) -> AsyncIterator[asyncpg.Pool]:
    pool = await asyncpg.create_pool(postgres_dsn, min_size=1, max_size=5)
    yield pool
    await pool.close()


@pytest.fixture
async def store(pool) -> PostgresAgentStore:
    store = PostgresAgentStore(pool)
    await store.ensure_schema()
    await pool.execute("TRUNCATE agent_blocklist, agent_reports")
    return store


async def add_task(pool, url: str, probability: float, completed: datetime = NOW) -> None:
    await tasks_repo.ensure_schema(pool)
    result = TaskResult(probability >= 0.5, probability, "1")
    await tasks_repo.save_result(pool, uuid.uuid4(), url, "api", completed, result)
    await pool.execute("UPDATE tasks SET completed_at = $1 WHERE url = $2", completed, url)


async def test_schema_creation_is_repeatable(store):
    await store.ensure_schema()


async def test_blocklist_add_is_an_upsert(store):
    await store.blocklist_add("evil.test", "первая причина", "agent:a")
    entry = await store.blocklist_add("evil.test", "вторая причина", "agent:b")

    assert (entry.reason, entry.added_by) == ("вторая причина", "agent:b")
    assert len(await store.blocklist_list()) == 1


async def test_blocked_domain_blocks_its_subdomains_but_not_neighbours(store):
    await store.blocklist_add("evil.test", "фишинг", "agent:a")

    assert (await store.blocklist_get("evil.test")).host == "evil.test"
    assert (await store.blocklist_get("login.evil.test")).host == "evil.test"
    assert (await store.blocklist_get("a.b.evil.test")).host == "evil.test"
    assert await store.blocklist_get("notevil.test") is None
    assert await store.blocklist_get("test") is None


async def test_most_specific_blocklist_entry_wins(store):
    await store.blocklist_add("evil.test", "общий", "agent:a")
    await store.blocklist_add("login.evil.test", "точный", "agent:a")

    assert (await store.blocklist_get("x.login.evil.test")).reason == "точный"


async def test_blocklist_remove(store):
    await store.blocklist_add("evil.test", "фишинг", "agent:a")

    assert await store.blocklist_remove("evil.test") is True
    assert await store.blocklist_remove("evil.test") is False
    assert await store.blocklist_get("evil.test") is None


async def test_report_roundtrip_with_evidence_and_screenshot(store):
    new = NewReport(
        url="http://login.evil.test/signin?a=1",
        host="login.evil.test",
        verdict=Verdict.PHISHING,
        confidence=0.93,
        summary="## Вывод\nФишинг под PayPal.",
        evidence=[{"tool": "score_url", "result": {"phishing_probability": 0.97}}],
    )

    saved = await store.save_report(new, b"\x89PNG-bytes")

    assert saved.has_screenshot is True
    report = await store.get_report(saved.report_id)
    assert report is not None
    assert report.verdict is Verdict.PHISHING
    assert report.evidence == new.evidence
    assert report.summary == new.summary
    assert await store.report_screenshot(saved.report_id) == b"\x89PNG-bytes"


async def test_report_without_screenshot_and_listing_is_light(store):
    new = NewReport(
        url="http://a.test/",
        host="a.test",
        verdict=Verdict.UNKNOWN,
        confidence=0.2,
        summary="Данных мало",
        evidence=[{"tool": "domain_info"}],
    )
    saved = await store.save_report(new, None)

    assert saved.has_screenshot is False
    assert await store.report_screenshot(saved.report_id) is None
    listed = await store.list_reports()
    assert [r.report_id for r in listed] == [saved.report_id]
    assert listed[0].evidence == []


async def test_unknown_or_malformed_report_id_is_none(store):
    assert await store.get_report(str(uuid.uuid4())) is None
    assert await store.get_report("не-uuid") is None


async def test_host_history_counts_done_checks_of_exact_host(store, pool):
    await add_task(pool, "http://login.evil.test/a", 0.97, datetime(2026, 12, 1, tzinfo=UTC))
    await add_task(
        pool, "HTTPS://user:pw@Login.Evil.Test:8443/b?x=1", 0.30, datetime(2026, 12, 2, tzinfo=UTC)
    )
    await add_task(pool, "login.evil.test/c", 0.88, datetime(2026, 12, 3, tzinfo=UTC))
    await add_task(pool, "http://evil.test/", 0.99)
    await add_task(pool, "http://notlogin.evil.test/", 0.99)
    await tasks_repo.insert_pending(pool, uuid.uuid4(), "http://login.evil.test/pending", NOW)

    history = await store.host_history("login.evil.test")

    assert history.checks == 3
    assert history.phishing_verdicts == 2
    assert history.last_probability == 0.88
    assert history.last_checked_at == datetime(2026, 12, 3, tzinfo=UTC)


async def test_host_without_checks_has_empty_history(store, pool):
    await tasks_repo.ensure_schema(pool)

    history = await store.host_history("never-seen.test")

    assert (history.checks, history.phishing_verdicts) == (0, 0)
    assert history.last_probability is None and history.last_checked_at is None


async def test_missing_tasks_table_gives_empty_history(store, pool):
    await pool.execute("DROP TABLE IF EXISTS tasks")

    history = await store.host_history("evil.test")

    assert history.checks == 0
    await tasks_repo.ensure_schema(pool)
