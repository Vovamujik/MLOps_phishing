"""score_url: скоринг ML-моделью через существующий конвейер.

Агент не грузит модель сам: он ставит URL в очередь через `POST /api/v1/tasks` и опрашивает
`GET /api/v1/tasks/{id}`. Так оценка проходит тот же путь, что у любого клиента (очередь,
воркер, версия модели из реестра), а трейс агента продолжается в API и воркере.

Известное ограничение модели: в обучающем датасете у легитимных URL почти нет пути, и
модель завышает оценку любому адресу с путём (github.com/login получает 0.99). Чинится это
данными, а не кодом, поэтому инструмент не скрывает ошибку, а делает её видимой: кроме
оценки полного URL отдаёт оценку того же хоста без пути. Заметная разница означает, что
оценку поднял путь, а не домен, и агент сверяет её с остальными инструментами.
"""

import asyncio
import time
import uuid
from urllib.parse import urlsplit

import httpx
from opentelemetry.propagate import inject
from pydantic import BaseModel, Field, ValidationError

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolError, ToolResult
from mlops_phishing.config import Settings

POLL_INTERVAL = 0.3
RESULT_TIMEOUT = 15.0
MODEL_NOTE = (
    "Модель видит только строку URL (не страницу, не домен и не сертификат): "
    "оценку нужно сверять с остальными инструментами."
)
PATH_NOTE = (
    "Известное ограничение: в обучающих данных у легитимных URL почти нет пути, поэтому "
    "модель завышает оценку адресам с путём. host_only_probability — оценка того же хоста "
    "без пути; если она заметно ниже, оценку подняли путь и параметры, а не домен."
)
# С какой разницы считаем, что оценку подняли путь и параметры
PATH_GAP = 0.2


class ScoreArgs(BaseModel):
    url: str = Field(description="Проверяемый URL целиком, со схемой http:// или https://.")


class PipelineTask(BaseModel):
    status: str
    is_phishing: bool | None = None
    phishing_probability: float | None = None
    model_version: str | None = None


def host_only_url(url: str) -> str | None:
    """Тот же адрес без пути и параметров; None, если их и так нет или адрес не разобрать."""
    parts = urlsplit(url)
    if not parts.netloc or (parts.path in ("", "/") and not parts.query):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def _headers() -> dict[str, str]:
    """Контекст трейса: сквозной трейс агента → API → очередь → воркер."""
    headers: dict[str, str] = {}
    inject(headers)
    return headers


def _rejection(response: httpx.Response) -> str:
    """Причина 422 из тела FastAPI, коротко."""
    try:
        detail = response.json()["detail"]
        reasons = "; ".join(item["msg"] for item in detail)
    except (ValueError, KeyError, TypeError):
        reasons = "неверный формат"
    return f"URL не принят: {reasons[:200]}"


class PipelineClient:
    """Клиент API конвейера: поставить URL на скоринг и дождаться результата."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        poll_interval: float = POLL_INTERVAL,
        timeout: float = RESULT_TIMEOUT,
    ) -> None:
        self._http = http
        # Адреса строим сами от базового URL, а не берём status_url/Location: там может
        # быть внешний хост
        self._base = base_url.rstrip("/") + "/api/v1/tasks"
        self._poll_interval = poll_interval
        self._timeout = timeout

    async def score(self, url: str) -> tuple[uuid.UUID, PipelineTask]:
        try:
            task_id = await self._submit(url)
            return task_id, await self._wait(task_id)
        except httpx.HTTPError as exc:
            raise ToolError("API конвейера недоступно, оценки ML-модели нет") from exc

    async def _submit(self, url: str) -> uuid.UUID:
        response = await self._http.post(self._base, json={"url": url}, headers=_headers())
        if response.status_code == httpx.codes.SERVICE_UNAVAILABLE:
            retry = response.headers.get("Retry-After")
            hint = f" Повтор через {retry} с." if retry else ""
            raise ToolError(f"Очередь конвейера заполнена или брокер недоступен.{hint}")
        if response.status_code == httpx.codes.UNPROCESSABLE_ENTITY:
            raise ToolError(_rejection(response))
        if response.status_code != httpx.codes.ACCEPTED:
            raise ToolError(f"Конвейер ответил {response.status_code}")
        try:
            # UUID, а не строка: task_id попадает в путь следующего запроса
            return uuid.UUID(response.json()["task_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ToolError("Конвейер вернул ответ без task_id") from exc

    async def _wait(self, task_id: uuid.UUID) -> PipelineTask:
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            response = await self._http.get(f"{self._base}/{task_id}", headers=_headers())
            # 404: воркер ещё не записал строку, это нормально
            if response.status_code != httpx.codes.NOT_FOUND:
                if response.status_code != httpx.codes.OK:
                    raise ToolError(f"Конвейер ответил {response.status_code} при опросе задачи")
                task = self._parse(response)
                if task.status == "DONE":
                    return task
            await asyncio.sleep(self._poll_interval)
        raise ToolError(f"Результат скоринга не готов за {self._timeout:g} с")

    @staticmethod
    def _parse(response: httpx.Response) -> PipelineTask:
        try:
            return PipelineTask.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise ToolError("Конвейер вернул непонятный результат") from exc


def score_url_tool(
    settings: Settings,
    http: httpx.AsyncClient,
    poll_interval: float = POLL_INTERVAL,
    timeout: float = RESULT_TIMEOUT,
) -> Tool:
    client = PipelineClient(http, settings.agent_pipeline_url, poll_interval, timeout)

    async def host_only_score(url: str) -> float | None:
        """Оценка хоста без пути. Вторая оценка — уточнение: её сбой не роняет инструмент."""
        bare = host_only_url(url)
        if bare is None:
            return None
        try:
            _, task = await client.score(bare)
        except ToolError:
            return None
        return task.phishing_probability

    async def handler(args: ScoreArgs, ctx: ToolContext) -> ToolResult:
        (task_id, task), host_probability = await asyncio.gather(
            client.score(args.url), host_only_score(args.url)
        )
        if task.phishing_probability is None or task.is_phishing is None:
            raise ToolError("Конвейер вернул готовую задачу без оценки")
        verdict = "фишинг" if task.is_phishing else "не фишинг"
        content: dict[str, object] = {
            "phishing_probability": task.phishing_probability,
            "is_phishing": task.is_phishing,
            "model_version": task.model_version,
            "task_id": str(task_id),
            "note": MODEL_NOTE,
        }
        summary = f"ML-модель: {task.phishing_probability:.2f}, {verdict} (v{task.model_version})"
        if host_probability is not None:
            content["host_only_probability"] = host_probability
            content["path_raises_score"] = task.phishing_probability - host_probability >= PATH_GAP
            content["note"] = f"{MODEL_NOTE} {PATH_NOTE}"
            summary += f"; только хост: {host_probability:.2f}"
        return ToolResult(content=content, summary=summary)

    return Tool(
        name="score_url",
        description=(
            "Оценивает URL нашей ML-моделью через очередь и воркер конвейера. Возвращает "
            "вероятность фишинга (0..1), вердикт модели и версию модели. Вызывай первым для "
            "любого URL. Важно: модель видит только текст адреса, поэтому высокая оценка "
            "требует подтверждения другими инструментами, а низкая не доказывает безопасность. "
            "Для адреса с путём дополнительно возвращает host_only_probability — оценку хоста "
            "без пути: модель завышает оценку адресам с путём, и разница это показывает."
        ),
        args_model=ScoreArgs,
        handler=handler,
    )
