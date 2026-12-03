"""Быстрая проверка адреса для браузерного расширения: без LLM и без открытия страницы.

Расширение спрашивает про каждый переход, поэтому ответ должен занимать доли секунды и
ничего не стоить. Дорогое расследование агента (LLM, браузер) запускается отдельно и только
тогда, когда быстрая проверка подняла тревогу. Это каскад: дёшево на всё, дорого по порогу.

Правила уровней, по порядку:

1. `blocked` — хост или его родительский домен в блок-листе агента. ML не спрашиваем:
   человек или агент уже решил, что хост плохой.
2. `ok` без обращения к ML — домен в топе Tranco и это не площадка с пользовательским
   содержимым (github.io, web.app и подобные). Известные сайты не тревожим, а модель на них
   ошибается: она обучена на датасете, где у легитимных URL нет пути. Для площадок ранг
   говорит о платформе, а не о странице, поэтому они идут в ML.
3. Иначе оценивает ML-модель конвейера. Порог сравнивается с `trigger_score`: это оценка
   полного URL, но если хост без пути оценён ниже на `PATH_GAP` и больше, значит оценку
   подняли путь и параметры, а не домен, и берётся оценка хоста. `suspicious`, если
   `trigger_score >= threshold`, иначе `ok`.
4. `unknown` — конвейер не ответил (очередь полна, воркер лежит, таймаут). Расширение
   покажет «не удалось проверить», а не «безопасно»: молчание не доказывает безопасность.

К странице эта проверка не обращается: только строка URL, список Tranco и блок-лист.
"""

import asyncio
import logging
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel

from mlops_phishing.agent import metrics
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.guard import normalize_host
from mlops_phishing.agent.tools.popularity import describe
from mlops_phishing.agent.tools.scoring import PATH_GAP, PipelineClient, host_only_url
from mlops_phishing.agent.types import AgentStore, BlocklistEntry
from mlops_phishing.db import DEPENDENCY_ERRORS

log = logging.getLogger(__name__)

# Страница уже открыта, человек ждёт значок: дольше 5 с ждать результата незачем
QUICK_TIMEOUT = 5.0
MAX_REASON = 120


class Level(StrEnum):
    OK = "ok"
    SUSPICIOUS = "suspicious"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class Popularity(BaseModel):
    in_top: bool
    rank: int | None = None
    user_content_platform: bool = False


class QuickVerdict(BaseModel):
    url: str
    host: str
    level: Level
    reason: str
    ml_probability: float | None = None
    host_only_probability: float | None = None
    trigger_score: float | None = None
    threshold: float
    popular: Popularity
    blocklisted: bool = False


class QuickChecker(Protocol):
    async def check(self, url: str) -> QuickVerdict: ...


def shorten(text: str, limit: int = MAX_REASON) -> str:
    """Обрезать по границе слова с многоточием: причину читает человек на плашке."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(".,:;") + "…"


def pick_trigger_score(full: float, host_only: float | None) -> float:
    """Оценка для порога: полный URL, но если путь поднял её на PATH_GAP и больше — хост."""
    if host_only is not None and full - host_only >= PATH_GAP:
        return host_only
    return full


def popularity(host: str) -> Popularity:
    info = describe(host)
    rank = info.get("rank")
    return Popularity(
        in_top=bool(info["in_top"]),
        rank=rank if isinstance(rank, int) else None,
        user_content_platform=bool(info.get("user_content_platform")),
    )


class QuickCheck:
    """Быстрая проверка: блок-лист, список Tranco, ML-модель конвейера."""

    def __init__(self, pipeline: PipelineClient, store: AgentStore, threshold: float) -> None:
        self._pipeline = pipeline
        self._store = store
        self._threshold = threshold

    async def check(self, url: str) -> QuickVerdict:
        verdict = await self._decide(url)
        metrics.quick_checks.add(1, {"level": verdict.level.value})
        if verdict.level in (Level.SUSPICIOUS, Level.BLOCKED):
            # Только хост: в полном URL бывают токены и личные данные
            log.info("Быстрая проверка: %s -> %s", verdict.host, verdict.level.value)
        return verdict

    async def _decide(self, url: str) -> QuickVerdict:
        host = normalize_host(url)
        popular = popularity(host)
        base = QuickVerdict(
            url=url,
            host=host,
            level=Level.UNKNOWN,
            reason="Не удалось получить оценку ML-модели.",
            threshold=self._threshold,
            popular=popular,
        )

        entry = await self._blocklist_entry(host)
        if entry is not None:
            reason = f"Хост в блок-листе агента: {shorten(entry.reason)}"
            return base.model_copy(
                update={"level": Level.BLOCKED, "reason": reason, "blocklisted": True}
            )

        if popular.in_top and not popular.user_content_platform:
            reason = f"Известный сайт: место {popular.rank} в рейтинге Tranco."
            return base.model_copy(update={"level": Level.OK, "reason": reason})

        try:
            full, host_only = await self._scores(url)
        except ToolError as exc:
            log.warning("Быстрая проверка %s: нет оценки ML (%s)", host, exc)
            return base

        trigger = pick_trigger_score(full, host_only)
        scores = {
            "ml_probability": full,
            "host_only_probability": host_only,
            "trigger_score": trigger,
        }
        if trigger >= self._threshold:
            reason = f"ML-модель оценила адрес в {trigger:.2f} при пороге {self._threshold:.2f}."
            return base.model_copy(update={"level": Level.SUSPICIOUS, "reason": reason} | scores)
        reason = f"ML-модель не видит признаков фишинга: {trigger:.2f}."
        return base.model_copy(update={"level": Level.OK, "reason": reason} | scores)

    async def _blocklist_entry(self, host: str) -> BlocklistEntry | None:
        """Запись блок-листа; если база лежит, быстрая проверка идёт дальше без неё."""
        try:
            return await self._store.blocklist_get(host)
        except DEPENDENCY_ERRORS as exc:
            log.warning("Блок-лист недоступен: %s: %s", type(exc).__name__, exc)
            return None

    async def _scores(self, url: str) -> tuple[float, float | None]:
        """Оценка полного URL и хоста без пути. Сбой второй — не повод терять первую."""
        bare = host_only_url(url)

        async def host_score() -> float | None:
            if bare is None:
                return None
            try:
                _, task = await self._pipeline.score(bare)
            except ToolError:
                return None
            return task.phishing_probability

        (_, task), host_only = await asyncio.gather(self._pipeline.score(url), host_score())
        if task.phishing_probability is None:
            raise ToolError("Конвейер вернул готовую задачу без оценки")
        return task.phishing_probability, host_only
