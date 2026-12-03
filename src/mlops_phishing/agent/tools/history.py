"""check_history: что система уже знает о хосте — блок-лист и прошлые проверки конвейера."""

from typing import Any

from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolError, ToolResult
from mlops_phishing.agent.tools.guard import normalize_host
from mlops_phishing.agent.types import AgentStore
from mlops_phishing.db import DEPENDENCY_ERRORS

MAX_REASON = 300
STORE_DOWN = "База данных агента недоступна, истории и блок-листа нет"


class HistoryArgs(BaseModel):
    url: str = Field(description="URL или хост, по которому нужна история.")


def check_history_tool(store: AgentStore) -> Tool:
    async def handler(args: HistoryArgs, ctx: ToolContext) -> ToolResult:
        host = normalize_host(args.url)
        try:
            history = await store.host_history(host)
            entry = await store.blocklist_get(host)
        except DEPENDENCY_ERRORS as exc:
            raise ToolError(STORE_DOWN) from exc
        blocklist: dict[str, Any] = {"blocked": entry is not None}
        if entry is not None:
            blocklist |= {
                "matched_host": entry.host,
                "reason": entry.reason[:MAX_REASON],
                "added_by": entry.added_by,
                "added_at": entry.added_at.isoformat(),
            }
        content = {
            "host": host,
            "blocklist": blocklist,
            "history": {
                "checks": history.checks,
                "phishing_verdicts": history.phishing_verdicts,
                "last_probability": history.last_probability,
                "last_checked_at": history.last_checked_at.isoformat()
                if history.last_checked_at
                else None,
            },
        }
        status = "в блок-листе" if entry else "не в блок-листе"
        return ToolResult(
            content=content,
            summary=(
                f"{host}: {status}, проверок {history.checks}, из них фишинг "
                f"{history.phishing_verdicts}"
            ),
        )

    return Tool(
        name="check_history",
        description=(
            "Смотрит, что система уже знает о хосте: в блок-листе ли он (кем, когда и почему "
            "добавлен; заблокированный родительский домен тоже считается) и сколько раз его "
            "проверял конвейер, с каким исходом. Вызывай до дорогих проверок и перед "
            "добавлением в блок-лист. Принимает URL или хост."
        ),
        args_model=HistoryArgs,
        handler=handler,
    )
