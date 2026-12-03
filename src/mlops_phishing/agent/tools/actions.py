"""Действия агента: блок-лист и сохранение отчёта.

Блок-лист меняет состояние, которым пользуются другие, поэтому add/remove требуют
подтверждения человека (решение принимает цикл агента, а не модель). Отчёт только
дописывает запись и подтверждения не требует.
"""

import json
from typing import Any

from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import (
    EvidenceItem,
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
)
from mlops_phishing.agent.tools.guard import is_ip, normalize_host
from mlops_phishing.agent.types import AgentStore, NewReport, Verdict
from mlops_phishing.db import DEPENDENCY_ERRORS

# Общий объём доказательств отчёта: результаты инструментов бывают большими
MAX_EVIDENCE_BYTES = 50_000
REPORT_PATH = "/api/v1/agent/reports/"
STORE_DOWN = "База данных агента недоступна, действие не выполнено"


class BlockArgs(BaseModel):
    host: str = Field(description="Хост или URL, который нужно заблокировать, например evil.test.")
    reason: str = Field(
        min_length=3, max_length=300, description="Почему хост блокируется: на чём основан вывод."
    )


class UnblockArgs(BaseModel):
    host: str = Field(description="Хост или URL, который нужно убрать из блок-листа.")


class ReportArgs(BaseModel):
    url: str = Field(max_length=2000, description="Проверенный URL, к которому относится отчёт.")
    verdict: Verdict = Field(description="Итог: phishing, suspicious, legitimate или unknown.")
    confidence: float = Field(ge=0, le=1, description="Уверенность в вердикте от 0 до 1.")
    summary: str = Field(
        min_length=10,
        max_length=8000,
        description="Текст отчёта в Markdown: вывод, факты по инструментам, что осталось неясным.",
    )


def _shown_host(value: str) -> str:
    """Хост для вопроса человеку; если разобрать не вышло, показываем ввод как есть."""
    try:
        return normalize_host(value)
    except ToolError:
        return value[:100]


def _block_host(value: str) -> str:
    host = normalize_host(value)
    # Блокировка зоны («com») закрыла бы все её домены разом
    if "." not in host and not is_ip(host):
        raise ToolError(f"{host} — не домен: в блок-лист добавляется конкретный сайт")
    return host


def block_tools(store: AgentStore) -> list[Tool]:
    async def add(args: BlockArgs, ctx: ToolContext) -> ToolResult:
        host = _block_host(args.host)
        try:
            entry = await store.blocklist_add(host, args.reason, f"agent:{ctx.session_id}")
        except DEPENDENCY_ERRORS as exc:
            raise ToolError(STORE_DOWN) from exc
        return ToolResult(
            content={"host": entry.host, "blocked": True, "reason": entry.reason},
            summary=f"{entry.host} добавлен в блок-лист",
        )

    async def remove(args: UnblockArgs, ctx: ToolContext) -> ToolResult:
        host = normalize_host(args.host)
        try:
            removed = await store.blocklist_remove(host)
        except DEPENDENCY_ERRORS as exc:
            raise ToolError(STORE_DOWN) from exc
        summary = f"{host} убран из блок-листа" if removed else f"{host} не было в блок-листе"
        return ToolResult(content={"host": host, "removed": removed}, summary=summary)

    return [
        Tool(
            name="add_to_blocklist",
            description=(
                "Добавляет хост в блок-лист. Действие с побочным эффектом: перед выполнением "
                "человек подтверждает его. Вызывай только после проверки, когда вердикт "
                "phishing подкреплён фактами, или по просьбе пользователя. Причина должна "
                "ссылаться на найденные факты. Блокировка домена распространяется на его "
                "поддомены."
            ),
            args_model=BlockArgs,
            handler=add,
            requires_confirmation=True,
            describe_action=lambda args: (
                f"Добавить {_shown_host(args.host)} в блок-лист. Причина: {args.reason}"
            ),
        ),
        Tool(
            name="remove_from_blocklist",
            description=(
                "Убирает хост из блок-листа (например, ложное срабатывание). Действие с "
                "побочным эффектом: перед выполнением человек подтверждает его. Вызывай по "
                "просьбе пользователя."
            ),
            args_model=UnblockArgs,
            handler=remove,
            requires_confirmation=True,
            describe_action=lambda args: f"Убрать {_shown_host(args.host)} из блок-листа",
        ),
    ]


def collect_evidence(
    items: list[EvidenceItem], limit: int = MAX_EVIDENCE_BYTES
) -> list[dict[str, Any]]:
    """Результаты инструментов для отчёта; сверх лимита по объёму — пометка, а не обрезка."""
    evidence: list[dict[str, Any]] = []
    size = 0
    for index, item in enumerate(items):
        entry = {"tool": item.tool, "arguments": item.arguments, "result": item.content}
        size += len(json.dumps(entry, ensure_ascii=False, default=str).encode())
        if size > limit:
            evidence.append({"note": f"Доказательства обрезаны: пропущено {len(items) - index}"})
            break
        evidence.append(entry)
    return evidence


def save_report_tool(store: AgentStore) -> Tool:
    async def handler(args: ReportArgs, ctx: ToolContext) -> ToolResult:
        host = normalize_host(args.url)
        screenshot = ctx.artifacts.get(f"screenshot:{host}")
        report = NewReport(
            url=args.url,
            host=host,
            verdict=args.verdict,
            confidence=args.confidence,
            summary=args.summary,
            evidence=collect_evidence(ctx.evidence),
        )
        try:
            saved = await store.save_report(report, screenshot)
        except DEPENDENCY_ERRORS as exc:
            raise ToolError(STORE_DOWN) from exc
        return ToolResult(
            content={
                "report_id": saved.report_id,
                "path": REPORT_PATH + saved.report_id,
                "has_screenshot": saved.has_screenshot,
                "evidence_items": len(report.evidence),
            },
            summary=f"Отчёт сохранён: {args.verdict.value} ({args.confidence:.2f}), {host}",
        )

    return Tool(
        name="save_report",
        description=(
            "Сохраняет итоговый отчёт по URL: вердикт, уверенность и текст. К отчёту "
            "автоматически прикладываются результаты всех вызванных инструментов и скриншот "
            "страницы, если он был. Вызывай один раз в конце расследования, когда пользователь "
            "просит отчёт или сохранить результат. Возвращает report_id и путь к отчёту."
        ),
        args_model=ReportArgs,
        handler=handler,
    )
