"""Быстрая проверка расширения: уровни, порог по trigger_score, сбои конвейера, метрика."""

import logging
from datetime import UTC, datetime

import pytest

from mlops_phishing.agent.quickcheck import Level, QuickCheck, pick_trigger_score
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.agent.tools.scoring import PipelineTask
from mlops_phishing.agent.types import BlocklistEntry

from .agent_fakes import MemoryStore
from .conftest import metric_value

THRESHOLD = 0.9
BAD = "http://secure-login.evil.test/signin/verify"
BAD_HOST = "http://secure-login.evil.test"


class FakePipeline:
    """Конвейер по адресам: URL -> оценка или ошибка. Запоминает, что у него спросили."""

    def __init__(self, scores: dict[str, float | ToolError]) -> None:
        self.scores = scores
        self.asked: list[str] = []

    async def score(self, url: str) -> tuple[str, PipelineTask]:
        self.asked.append(url)
        value = self.scores[url]
        if isinstance(value, ToolError):
            raise value
        task = PipelineTask(status="DONE", is_phishing=value >= 0.5, phishing_probability=value)
        return "task-id", task


def make(scores: dict[str, float | ToolError]) -> tuple[QuickCheck, FakePipeline, MemoryStore]:
    pipeline = FakePipeline(scores)
    store = MemoryStore()
    return QuickCheck(pipeline, store, THRESHOLD), pipeline, store  # type: ignore[arg-type]


async def test_blocklisted_host_is_blocked_without_asking_ml() -> None:
    check, pipeline, store = make({})
    store.blocklist["evil.test"] = BlocklistEntry(
        host="evil.test", reason="фишинг", added_by="agent", added_at=datetime.now(UTC)
    )

    verdict = await check.check(BAD)

    assert verdict.level is Level.BLOCKED
    assert verdict.blocklisted
    assert "фишинг" in verdict.reason
    assert pipeline.asked == []


async def test_popular_domain_is_ok_without_asking_ml() -> None:
    check, pipeline, _ = make({})

    verdict = await check.check("https://github.com/login?next=/")

    assert verdict.level is Level.OK
    assert verdict.popular.in_top
    assert verdict.popular.rank is not None
    assert verdict.ml_probability is None
    assert pipeline.asked == []


async def test_user_content_platform_goes_to_ml() -> None:
    url = "https://paypal-login.github.io/signin"
    check, pipeline, _ = make({url: 0.97, "https://paypal-login.github.io": 0.95})

    verdict = await check.check(url)

    assert verdict.popular.user_content_platform
    assert verdict.level is Level.SUSPICIOUS
    assert url in pipeline.asked


async def test_score_at_threshold_is_suspicious() -> None:
    check, _, _ = make({BAD: 0.9, BAD_HOST: 0.9})

    verdict = await check.check(BAD)

    assert verdict.level is Level.SUSPICIOUS
    assert verdict.trigger_score == 0.9
    assert verdict.threshold == THRESHOLD


async def test_low_score_is_ok() -> None:
    url = "http://notes.small-site.test/"
    check, _, _ = make({url: 0.12})

    verdict = await check.check(url)

    assert verdict.level is Level.OK
    assert verdict.ml_probability == 0.12
    assert verdict.host_only_probability is None


async def test_path_raised_score_falls_back_to_host_score() -> None:
    check, _, _ = make({BAD: 0.99, BAD_HOST: 0.59})

    verdict = await check.check(BAD)

    assert verdict.ml_probability == 0.99
    assert verdict.host_only_probability == 0.59
    assert verdict.trigger_score == 0.59
    assert verdict.level is Level.OK


async def test_host_score_failure_keeps_full_score() -> None:
    check, _, _ = make({BAD: 0.97, BAD_HOST: ToolError("очередь")})

    verdict = await check.check(BAD)

    assert verdict.level is Level.SUSPICIOUS
    assert verdict.host_only_probability is None
    assert verdict.trigger_score == 0.97


async def test_pipeline_failure_is_unknown_not_ok() -> None:
    check, _, _ = make({BAD: ToolError("API конвейера недоступно"), BAD_HOST: 0.5})

    verdict = await check.check(BAD)

    assert verdict.level is Level.UNKNOWN
    assert verdict.ml_probability is None


async def test_store_failure_does_not_break_the_check() -> None:
    check, _, store = make({BAD: 0.2, BAD_HOST: 0.2})
    store.error = ConnectionRefusedError("db down")

    verdict = await check.check(BAD)

    assert verdict.level is Level.OK


@pytest.mark.parametrize(
    ("full", "host", "expected"),
    [(0.99, 0.59, 0.59), (0.99, 0.8, 0.99), (0.99, 0.78, 0.78), (0.5, None, 0.5)],
)
def test_pick_trigger_score(full: float, host: float | None, expected: float) -> None:
    assert pick_trigger_score(full, host) == pytest.approx(expected)


async def test_metric_and_log_without_full_url(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    check, _, _ = make({BAD: 0.97, BAD_HOST: 0.95})
    before = metric_value("agent.quick_checks", level="suspicious")

    await check.check(BAD)

    assert metric_value("agent.quick_checks", level="suspicious") == before + 1
    assert "secure-login.evil.test -> suspicious" in caplog.text
    assert "signin" not in caplog.text


def test_long_reason_is_cut_at_a_word_boundary():
    from mlops_phishing.agent.quickcheck import shorten

    assert shorten("короткая причина") == "короткая причина"
    cut = shorten("слово " * 40)
    assert cut.endswith("слово…")
    assert len(cut) <= 121
