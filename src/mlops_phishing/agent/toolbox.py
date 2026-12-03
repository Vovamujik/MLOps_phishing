"""Сборка реестра инструментов агента из зависимостей."""

from dataclasses import dataclass

import httpx

from mlops_phishing.agent.tools.actions import block_tools, save_report_tool
from mlops_phishing.agent.tools.base import ToolRegistry
from mlops_phishing.agent.tools.guard import UrlGuard
from mlops_phishing.agent.tools.history import check_history_tool
from mlops_phishing.agent.tools.lexical import explain_url_features_tool
from mlops_phishing.agent.tools.network import domain_info_tool, tls_certificate_tool
from mlops_phishing.agent.tools.page import inspect_page_tool
from mlops_phishing.agent.tools.popularity import domain_popularity_tool
from mlops_phishing.agent.tools.scoring import score_url_tool
from mlops_phishing.agent.types import AgentStore, PageAnalyst, Screenshotter
from mlops_phishing.config import Settings


@dataclass(frozen=True)
class ToolDeps:
    settings: Settings
    http: httpx.AsyncClient
    store: AgentStore
    page_analyst: PageAnalyst
    screenshotter: Screenshotter | None
    guard: UrlGuard


def build_registry(deps: ToolDeps) -> ToolRegistry:
    """Все десять инструментов; порядок — от дешёвых проверок к действиям."""
    return ToolRegistry(
        [
            score_url_tool(deps.settings, deps.http),
            explain_url_features_tool(),
            domain_popularity_tool(),
            domain_info_tool(deps.settings, deps.http, deps.guard),
            tls_certificate_tool(deps.settings, deps.guard),
            inspect_page_tool(
                deps.settings, deps.http, deps.guard, deps.page_analyst, deps.screenshotter
            ),
            check_history_tool(deps.store),
            *block_tools(deps.store),
            save_report_tool(deps.store),
        ]
    )
