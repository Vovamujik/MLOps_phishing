"""PostgresAgentStore: память агента — блок-лист, отчёты, история проверок хоста.

Все запросы параметризованные: хосты и тексты приходят от модели, то есть из внешнего ввода.
"""

import json
import uuid
from typing import Any

import asyncpg

from mlops_phishing.agent.tools.guard import parent_domains
from mlops_phishing.agent.types import BlocklistEntry, HostHistory, NewReport, Report, Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_blocklist (
    host text PRIMARY KEY,
    reason text NOT NULL,
    added_by text NOT NULL,
    added_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS agent_reports (
    report_id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    url text,
    host text,
    verdict text,
    confidence double precision,
    summary text,
    evidence jsonb,
    screenshot bytea
)
"""

# Хост из url задачи: после схемы и логина, до порта, пути, query или фрагмента.
# Сравнение идёт по точному хосту: www.evil.test и evil.test — разные записи истории
_HOST_PATTERN = r"^(?:[a-z][a-z0-9+.-]*://)?(?:[^/?#@]*@)?([^/?#:]*)"

_REPORT_COLUMNS = (
    "report_id, created_at, url, host, verdict, confidence, summary, screenshot IS NOT NULL"
    " AS has_screenshot"
)
MAX_LIST = 100


def _entry(row: asyncpg.Record) -> BlocklistEntry:
    return BlocklistEntry(**dict(row))


def _report(row: asyncpg.Record, evidence: list[dict[str, Any]]) -> Report:
    return Report(
        report_id=str(row["report_id"]),
        created_at=row["created_at"],
        url=row["url"],
        host=row["host"],
        verdict=Verdict(row["verdict"]),
        confidence=row["confidence"],
        summary=row["summary"],
        evidence=evidence,
        has_screenshot=row["has_screenshot"],
    )


class PostgresAgentStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def ensure_schema(self) -> None:
        """Создать таблицы, если их нет. Безопасно при каждом старте."""
        await self._pool.execute(SCHEMA)

    async def host_history(self, host: str) -> HostHistory:
        """Прошлые проверки хоста конвейером: считаются готовые задачи из таблицы tasks.

        Таблицы tasks может не быть (агент поднят раньше конвейера): это пустая история.
        """
        try:
            row = await self._pool.fetchrow(
                """
                SELECT count(*) AS checks,
                       count(*) FILTER (WHERE is_phishing) AS phishing_verdicts,
                       (array_agg(phishing_probability ORDER BY completed_at DESC))[1]
                           AS last_probability,
                       max(completed_at) AS last_checked_at
                FROM tasks
                WHERE status = 'DONE' AND substring(lower(url) from $2::text) = $1
                """,
                host,
                _HOST_PATTERN,
            )
        except asyncpg.UndefinedTableError:
            return HostHistory(host=host)
        return HostHistory(host=host, **dict(row)) if row else HostHistory(host=host)

    async def blocklist_get(self, host: str) -> BlocklistEntry | None:
        """Запись о хосте или о его родительском домене.

        Заблокирован evil.test — значит, login.evil.test тоже заблокирован. Если записей
        несколько, берётся самая конкретная (самый длинный домен).
        """
        row = await self._pool.fetchrow(
            "SELECT host, reason, added_by, added_at FROM agent_blocklist"
            " WHERE host = ANY($1::text[]) ORDER BY length(host) DESC LIMIT 1",
            parent_domains(host),
        )
        return _entry(row) if row else None

    async def blocklist_add(self, host: str, reason: str, added_by: str) -> BlocklistEntry:
        row = await self._pool.fetchrow(
            """
            INSERT INTO agent_blocklist (host, reason, added_by) VALUES ($1, $2, $3)
            ON CONFLICT (host) DO UPDATE
                SET reason = EXCLUDED.reason, added_by = EXCLUDED.added_by, added_at = now()
            RETURNING host, reason, added_by, added_at
            """,
            host,
            reason,
            added_by,
        )
        return _entry(row)

    async def blocklist_remove(self, host: str) -> bool:
        status = await self._pool.execute("DELETE FROM agent_blocklist WHERE host = $1", host)
        return status == "DELETE 1"

    async def blocklist_list(self, limit: int = MAX_LIST) -> list[BlocklistEntry]:
        rows = await self._pool.fetch(
            "SELECT host, reason, added_by, added_at FROM agent_blocklist"
            " ORDER BY added_at DESC LIMIT $1",
            _clamp(limit),
        )
        return [_entry(row) for row in rows]

    async def save_report(self, report: NewReport, screenshot: bytes | None) -> Report:
        row = await self._pool.fetchrow(
            f"""
            INSERT INTO agent_reports
                (report_id, url, host, verdict, confidence, summary, evidence, screenshot)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8)
            RETURNING {_REPORT_COLUMNS}
            """,  # noqa: S608 — список колонок — константа модуля
            uuid.uuid4(),
            report.url,
            report.host,
            report.verdict.value,
            report.confidence,
            report.summary,
            json.dumps(report.evidence, ensure_ascii=False, default=str),
            screenshot,
        )
        return _report(row, report.evidence)

    async def get_report(self, report_id: str) -> Report | None:
        try:
            key = uuid.UUID(report_id)
        except ValueError:
            return None
        row = await self._pool.fetchrow(
            f"SELECT {_REPORT_COLUMNS}, evidence FROM agent_reports WHERE report_id = $1",  # noqa: S608
            key,
        )
        return _report(row, json.loads(row["evidence"] or "[]")) if row else None

    async def report_screenshot(self, report_id: str) -> bytes | None:
        try:
            key = uuid.UUID(report_id)
        except ValueError:
            return None
        return await self._pool.fetchval(
            "SELECT screenshot FROM agent_reports WHERE report_id = $1", key
        )

    async def list_reports(self, limit: int = 20) -> list[Report]:
        """Лёгкий список: без evidence (он до 50 КБ на отчёт) и без скриншотов.

        Полный отчёт с доказательствами отдаёт get_report.
        """
        rows = await self._pool.fetch(
            f"SELECT {_REPORT_COLUMNS} FROM agent_reports ORDER BY created_at DESC LIMIT $1",  # noqa: S608
            _clamp(limit),
        )
        return [_report(row, []) for row in rows]


def _clamp(limit: int) -> int:
    return max(1, min(limit, MAX_LIST))
