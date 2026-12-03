"""Заглушки для тестов агента: скриптованная модель, резолвер, хранилище, аналитик, скриншотер."""

import copy
import socket
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from mlops_phishing.agent.llm import Completion, LLMError, Message, ToolCall
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import UrlGuard
from mlops_phishing.agent.types import (
    BlocklistEntry,
    HostHistory,
    NewReport,
    PageFindings,
    PageSnapshot,
    Report,
)


def reply(
    text: str = "", *calls: tuple[str, str, str], prompt: int = 10, out: int = 5
) -> Completion:
    """Ответ модели: текст и вызовы инструментов в виде (id, имя, аргументы JSON)."""
    return Completion(
        text=text,
        tool_calls=[ToolCall(*call) for call in calls],
        prompt_tokens=prompt,
        completion_tokens=out,
    )


class ScriptedModel:
    """ChatModel, отвечающая по сценарию. Исключение в сценарии бросается, а не возвращается."""

    def __init__(self, *script: Completion | Exception) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        purpose: str,
    ) -> Completion:
        # История дальше меняется, поэтому запоминаем копию того, что видела модель
        self.requests.append(
            {"messages": copy.deepcopy(list(messages)), "tools": tools, "purpose": purpose}
        )
        if not self.script:
            raise LLMError("сценарий закончился")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


def make_guard(
    table: dict[str, list[str]] | None = None, allowed: tuple[str, ...] = ()
) -> UrlGuard:
    """UrlGuard с подменным резолвером: хосты из table, остальные не резолвятся."""
    records = table or {}

    async def resolver(host: str, port: int) -> list[str]:
        if host not in records:
            raise socket.gaierror(f"{host} не найден")
        return records[host]

    return UrlGuard(allowed, resolver)


class MemoryStore:
    """AgentStore в памяти. Родительские домены блок-листа работают, как в Postgres."""

    def __init__(self) -> None:
        self.blocklist: dict[str, BlocklistEntry] = {}
        self.reports: dict[str, tuple[Report, bytes | None]] = {}
        self.history: dict[str, HostHistory] = {}
        self.error: Exception | None = None

    def _check(self) -> None:
        if self.error is not None:
            raise self.error

    async def ensure_schema(self) -> None:
        self._check()

    async def host_history(self, host: str) -> HostHistory:
        self._check()
        return self.history.get(host, HostHistory(host=host))

    async def blocklist_get(self, host: str) -> BlocklistEntry | None:
        self._check()
        labels = host.split(".")
        for i in range(max(len(labels) - 1, 1)):
            if (entry := self.blocklist.get(".".join(labels[i:]))) is not None:
                return entry
        return None

    async def blocklist_add(self, host: str, reason: str, added_by: str) -> BlocklistEntry:
        self._check()
        entry = BlocklistEntry(host=host, reason=reason, added_by=added_by, added_at=NOW)
        self.blocklist[host] = entry
        return entry

    async def blocklist_remove(self, host: str) -> bool:
        self._check()
        return self.blocklist.pop(host, None) is not None

    async def blocklist_list(self, limit: int = 100) -> list[BlocklistEntry]:
        self._check()
        return list(self.blocklist.values())[:limit]

    async def save_report(self, report: NewReport, screenshot: bytes | None) -> Report:
        self._check()
        saved = Report(
            **report.model_dump(),
            report_id=str(uuid.uuid4()),
            created_at=NOW,
            has_screenshot=screenshot is not None,
        )
        self.reports[saved.report_id] = (saved, screenshot)
        return saved

    async def get_report(self, report_id: str) -> Report | None:
        self._check()
        return self.reports[report_id][0] if report_id in self.reports else None

    async def report_screenshot(self, report_id: str) -> bytes | None:
        self._check()
        return self.reports[report_id][1] if report_id in self.reports else None

    async def list_reports(self, limit: int = 20) -> list[Report]:
        self._check()
        return [report for report, _ in self.reports.values()][:limit]


class StubAnalyst:
    """Аналитик страницы: запоминает снимок и отдаёт заданные findings."""

    def __init__(self, findings: PageFindings | None = None) -> None:
        self.findings = findings or PageFindings(page_kind="login", brand="PayPal")
        self.snapshots: list[PageSnapshot] = []

    async def analyze(self, snapshot: PageSnapshot) -> PageFindings:
        self.snapshots.append(snapshot)
        return self.findings


class StubScreenshotter:
    def __init__(self, png: bytes = b"\x89PNG", error: str | None = None) -> None:
        self.png = png
        self.error = error
        self.urls: list[str] = []

    async def capture(self, url: str) -> bytes:
        self.urls.append(url)
        if self.error is not None:
            raise ToolError(self.error)
        return self.png
