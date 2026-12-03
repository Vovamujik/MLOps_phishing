"""Сборка агента из настроек: единственное место, которое знает все реализации.

Остальные модули зависят от протоколов из types.py. Здесь они соединяются: шлюз LLM,
изолированный аналитик страницы, инструменты, хранилище, браузер. И сервис, и CLI
получают готовый AgentRuntime и закрывают его одним вызовом.
"""

import asyncio
import logging
from dataclasses import dataclass

import asyncpg
import httpx

from mlops_phishing import db
from mlops_phishing.agent.browser import PlaywrightScreenshotter
from mlops_phishing.agent.intake import ImageIntake
from mlops_phishing.agent.investigator import Investigator
from mlops_phishing.agent.llm import OpenAIChatModel
from mlops_phishing.agent.page_analyst import LLMPageAnalyst
from mlops_phishing.agent.quickcheck import QUICK_TIMEOUT, QuickCheck, QuickChecker
from mlops_phishing.agent.store import PostgresAgentStore
from mlops_phishing.agent.toolbox import ToolDeps, build_registry
from mlops_phishing.agent.tools.guard import UrlGuard, parse_allowed_hosts
from mlops_phishing.agent.tools.scoring import PipelineClient
from mlops_phishing.agent.types import Agent, AgentStore
from mlops_phishing.config import Settings

log = logging.getLogger(__name__)


@dataclass
class AgentRuntime:
    """Собранный агент и ресурсы, которые нужно закрыть при остановке."""

    agent: Agent
    store: AgentStore
    quick: QuickChecker
    pool: asyncpg.Pool
    http: httpx.AsyncClient
    screenshotter: PlaywrightScreenshotter | None

    async def aclose(self) -> None:
        if self.screenshotter is not None:
            await self.screenshotter.aclose()
        await self.http.aclose()
        await db.close_pool(self.pool)


async def open_runtime(settings: Settings) -> AgentRuntime:
    """Собрать агента. Без ключа LLM падает сразу: LLMNotConfiguredError."""
    # Первым: без ключа незачем открывать пул и клиент
    chat_model = OpenAIChatModel(settings)
    pool = await db.create_pool(settings)
    store = PostgresAgentStore(pool)
    try:
        async with asyncio.timeout(settings.health_check_timeout):
            await store.ensure_schema()
    except db.DEPENDENCY_ERRORS as exc:
        # База лежит — агент всё равно стартует: расследование работает и без неё,
        # а инструменты истории, блок-листа и отчётов честно вернут ошибку
        log.warning("Таблицы агента не проверены: %s: %s", type(exc).__name__, exc)

    http = httpx.AsyncClient(timeout=settings.agent_fetch_timeout)
    guard = UrlGuard(parse_allowed_hosts(settings.agent_allowed_private_hosts))
    screenshotter = PlaywrightScreenshotter(settings, guard) if settings.agent_screenshots else None
    registry = build_registry(
        ToolDeps(
            settings=settings,
            http=http,
            store=store,
            # Аналитик страницы и чтение картинок — отдельные вызовы той же модели без
            # инструментов: недоверенное содержимое до расследователя не доходит
            page_analyst=LLMPageAnalyst(chat_model),
            screenshotter=screenshotter,
            guard=guard,
        )
    )
    agent = Investigator(chat_model, registry, ImageIntake(chat_model), settings.agent_max_steps)
    pipeline = PipelineClient(http, settings.agent_pipeline_url, timeout=QUICK_TIMEOUT)
    quick = QuickCheck(pipeline, store, settings.agent_quick_threshold)
    log.info(
        "Агент собран: модель %s, инструментов %d, скриншоты %s",
        settings.llm_model,
        len(registry.names),
        "включены" if screenshotter is not None else "выключены",
    )
    return AgentRuntime(
        agent=agent,
        store=store,
        quick=quick,
        pool=pool,
        http=http,
        screenshotter=screenshotter,
    )
