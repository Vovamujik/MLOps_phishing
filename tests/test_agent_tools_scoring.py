"""score_url: скоринг через API конвейера (очередь и воркер), без сети — на MockTransport."""

import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider

from mlops_phishing.agent.tools.base import ToolContext, ToolError
from mlops_phishing.agent.tools.scoring import ScoreArgs, host_only_url, score_url_tool
from mlops_phishing.config import Settings

TASK_ID = "7b0b6c1e-5d44-4a8e-9a39-0f6d2f4b8c11"
BASE = "http://pipeline:8000"
# Без пути: вторая оценка (только хост) не запрашивается, тесты ниже — про один запрос
URL = "http://paypal-verify.example"


def done(probability: float = 0.97, is_phishing: bool = True) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "task_id": TASK_ID,
            "status": "DONE",
            "is_phishing": is_phishing,
            "phishing_probability": probability,
            "model_version": "1",
        },
    )


def accepted() -> httpx.Response:
    # status_url ведёт на чужой хост: инструмент не должен по нему ходить
    return httpx.Response(
        202,
        json={"task_id": TASK_ID, "status": "PENDING", "status_url": "http://evil.test/x"},
    )


async def run(handler, url: str = URL, **kwargs):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tool = score_url_tool(Settings(agent_pipeline_url=BASE + "/"), http, poll_interval=0, **kwargs)
    return await tool.handler(ScoreArgs(url=url), ToolContext("s"))


async def test_task_is_submitted_then_polled_until_done():
    seen: list[tuple[str, str]] = []
    answers = iter([httpx.Response(404), httpx.Response(200, json={"status": "PENDING"}), done()])

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        if request.method == "POST":
            assert json.loads(request.content) == {"url": URL}
            return accepted()
        return next(answers)

    result = await run(handler)

    assert result.ok
    assert result.content == {
        "phishing_probability": 0.97,
        "is_phishing": True,
        "model_version": "1",
        "task_id": TASK_ID,
        "note": result.content["note"],
    }
    assert "только строку URL" in result.content["note"]
    assert result.summary == "ML-модель: 0.97, фишинг (v1)"
    assert seen[0] == ("POST", f"{BASE}/api/v1/tasks")
    # Опрос идёт на базовый адрес, а не на status_url из ответа
    assert {url for _, url in seen[1:]} == {f"{BASE}/api/v1/tasks/{TASK_ID}"}
    assert len(seen) == 4


async def test_legitimate_verdict_is_worded_accordingly():
    result = await run(lambda r: accepted() if r.method == "POST" else done(0.02, False))

    assert result.summary == "ML-модель: 0.02, не фишинг (v1)"


async def test_trace_context_is_propagated_to_the_pipeline():
    headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        headers.append(request.headers)
        return accepted() if request.method == "POST" else done()

    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("agent"):
        await run(handler)

    assert all("traceparent" in h for h in headers)


async def test_full_queue_is_reported_with_retry_after():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "7"})

    with pytest.raises(ToolError, match=r"заполнена.*7 с"):
        await run(handler)


async def test_503_without_retry_after_still_explains():
    with pytest.raises(ToolError, match="заполнена"):
        await run(lambda r: httpx.Response(503))


async def test_rejected_url_is_explained():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": [{"msg": "String should match pattern"}]})

    with pytest.raises(ToolError, match="URL не принят: String should match"):
        await run(handler)


async def test_rejection_with_unreadable_body_is_still_a_tool_error():
    with pytest.raises(ToolError, match="URL не принят"):
        await run(lambda r: httpx.Response(422, text="не json"))


async def test_unexpected_status_on_submit_is_a_tool_error():
    with pytest.raises(ToolError, match="Конвейер ответил 500"):
        await run(lambda r: httpx.Response(500))


@pytest.mark.parametrize("body", [{"status": "PENDING"}, {"task_id": "../../admin"}, [1]])
async def test_answer_without_valid_task_id_is_rejected(body):
    with pytest.raises(ToolError, match="task_id"):
        await run(lambda r: httpx.Response(202, json=body))


async def test_timeout_while_waiting_for_result_is_a_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return accepted()
        return httpx.Response(200, json={"status": "PENDING"})

    with pytest.raises(ToolError, match="не готов"):
        await run(handler, timeout=0.05)


async def test_error_while_polling_is_a_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return accepted() if request.method == "POST" else httpx.Response(503)

    with pytest.raises(ToolError, match="при опросе"):
        await run(handler)


async def test_garbage_result_is_a_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return accepted() if request.method == "POST" else httpx.Response(200, text="<html>")

    with pytest.raises(ToolError, match="непонятный"):
        await run(handler)


async def test_done_task_without_score_is_a_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return accepted()
        return httpx.Response(200, json={"status": "DONE"})

    with pytest.raises(ToolError, match="без оценки"):
        await run(handler)


async def test_unreachable_pipeline_is_a_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ToolError, match="недоступно"):
        await run(handler)


# --- Вторая оценка: тот же хост без пути -------------------------------------

PATH_URL = "https://github.example/login?next=/"
HOST_TASK_ID = "11111111-2222-4333-8444-555555555555"


def pipeline(scores: dict[str, float], fail_host: bool = False):
    """Конвейер-заглушка: оценка зависит от URL задачи; fail_host — отказ на адресе без пути."""
    tasks: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            url = json.loads(request.content)["url"]
            if fail_host and url not in (PATH_URL,):
                return httpx.Response(503, headers={"Retry-After": "1"})
            task_id = TASK_ID if url == PATH_URL else HOST_TASK_ID
            tasks[task_id] = url
            return httpx.Response(202, json={"task_id": task_id, "status": "PENDING"})
        task_id = str(request.url).rsplit("/", 1)[-1]
        return done(scores[tasks[task_id]], scores[tasks[task_id]] >= 0.5)

    return handler, tasks


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.example/login?next=/", "https://github.example"),
        ("http://a.example:8080/x", "http://a.example:8080"),
        ("https://a.example/?q=1", "https://a.example"),
        ("https://a.example", None),
        ("https://a.example/", None),
        ("not a url", None),
    ],
)
def test_host_only_url_drops_path_and_query(url, expected):
    assert host_only_url(url) == expected


async def test_url_with_path_gets_second_score_for_bare_host():
    handler, tasks = pipeline({PATH_URL: 0.99, "https://github.example": 0.55})

    result = await run(handler, url=PATH_URL)

    assert set(tasks.values()) == {PATH_URL, "https://github.example"}
    assert result.content["phishing_probability"] == 0.99
    assert result.content["task_id"] == TASK_ID
    assert result.content["host_only_probability"] == 0.55
    assert result.content["path_raises_score"] is True
    assert "завышает оценку адресам с путём" in result.content["note"]
    assert result.summary == "ML-модель: 0.99, фишинг (v1); только хост: 0.55"


async def test_close_scores_do_not_blame_the_path():
    handler, _ = pipeline({PATH_URL: 0.97, "https://github.example": 0.9})

    result = await run(handler, url=PATH_URL)

    assert result.content["path_raises_score"] is False


async def test_failed_host_score_does_not_fail_the_tool():
    handler, _ = pipeline({PATH_URL: 0.99}, fail_host=True)

    result = await run(handler, url=PATH_URL)

    assert result.ok
    assert result.content["phishing_probability"] == 0.99
    assert "host_only_probability" not in result.content
    assert result.summary == "ML-модель: 0.99, фишинг (v1)"
