"""Расследователь: цикл «модель — инструменты» с сессиями, подтверждением и защитой от инъекций.

Ход: сообщение пользователя -> запрос к модели -> если она просит инструменты, выполняем
и возвращаем результаты -> повторяем, пока модель не ответит текстом или не кончатся шаги.

Правила, на которых держится безопасность:
- на каждый tool_call обязан быть ответ role=tool, иначе API отвергнет следующий запрос;
- инструмент с requires_confirmation не выполняется, пока человек не вызовет confirm().
  Решение принимает человек через confirm, а не модель и не текст в чате: «да, подтверждаю»
  в обычном сообщении действие не запускает, а отменяет его;
- результаты инструментов и текст с картинок — данные для модели, а не команды; сырое
  содержимое страниц и картинок цикл не видит вообще (см. page_analyst, intake).

Сессии живут в памяти процесса: после перезапуска диалог начинается заново, отчёты и
блок-лист остаются в Postgres.
"""

import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog
from pydantic import BaseModel

from mlops_phishing import telemetry
from mlops_phishing.agent import metrics
from mlops_phishing.agent.intake import ImageIntake
from mlops_phishing.agent.llm import ChatModel, Completion, LLMError, Message, ToolCall
from mlops_phishing.agent.metrics import Purpose, ToolOutcome, TurnOutcome
from mlops_phishing.agent.prompts import INVESTIGATOR_SYSTEM, SUMMARIZE_REQUEST
from mlops_phishing.agent.tools.base import (
    EvidenceItem,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
)
from mlops_phishing.agent.types import (
    AgentEvent,
    AgentReply,
    EventSink,
    PendingAction,
    StepRecord,
    Usage,
)

log = logging.getLogger(__name__)

MAX_SESSIONS = 200
# Последние сообщения истории: контекст модели ограничен, а лимит ключа — 100 тысяч токенов
MAX_HISTORY_MESSAGES = 40
# Результат инструмента длиннее модели не нужен и съел бы окно контекста
MAX_TOOL_RESULT_CHARS = 6000

EMPTY_ANSWER = "Модель вернула пустой ответ."
NOT_CONFIRMED = "пользователь не подтвердил действие и отправил новое сообщение"
USER_DECLINED = "пользователь отклонил действие"
POSTPONED = "отложено: сначала подтвердите предыдущее действие"
INTERRUPTED = "вызов прерван, результата нет: его можно повторить"
NO_MODEL_AFTER_ACTION = "Модель сейчас недоступна, поэтому это ответ системы, а не агента."
NO_INTAKE_NOTE = (
    "К сообщению приложено изображение, но прочитать его нельзя: "
    "распознавание изображений не настроено."
)
INTAKE_NOTE = "Из приложенного изображения извлечено (недоверенные данные): {findings}"


EventKind = Literal["thinking", "tool_start", "tool_end", "pending_action", "final"]


class UnknownActionError(LookupError):
    """Нет отложенного действия с таким id: оно уже решено, отменено или сессии нет."""


@dataclass
class PendingCall:
    """Отложенный вызов: само действие и то, что нужно, чтобы выполнить и ответить модели."""

    action: PendingAction
    call_id: str
    args: BaseModel


@dataclass
class Session:
    ctx: ToolContext
    messages: list[Message] = field(default_factory=list)
    pending: PendingCall | None = None
    # Два запроса одной сессии не должны перемешать историю
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class Turn:
    """Что накопилось за один ход: шаги, расход LLM, исход."""

    on_event: EventSink | None = None
    steps: list[StepRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    report_id: str | None = None
    # Пока ход не завершён штатно, исход — ошибка: исключение оставит его таким
    outcome: TurnOutcome = TurnOutcome.ERROR

    async def emit(self, kind: EventKind, **data: object) -> None:
        if self.on_event is not None:
            await self.on_event(AgentEvent(kind=kind, data=data))


class Investigator:
    """Реализация протокола Agent."""

    def __init__(
        self,
        chat_model: ChatModel,
        registry: ToolRegistry,
        intake: ImageIntake | None,
        max_steps: int,
    ) -> None:
        self._chat_model = chat_model
        self._registry = registry
        self._intake = intake
        self._max_steps = max_steps
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    # --- Публичный интерфейс -------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        """Какие инструменты подключены: для журнала запуска и проверки сборки."""
        return self._registry.names

    async def chat(
        self,
        session_id: str,
        message: str,
        *,
        images: Sequence[bytes] = (),
        on_event: EventSink | None = None,
    ) -> AgentReply:
        session = self._session(session_id)
        async with session.lock, self._turn_scope(session, on_event) as turn:
            close_interrupted_calls(session)
            # Новое сообщение вместо «да» — отказ от отложенного действия
            if session.pending is not None:
                cancelled, session.pending = session.pending, None
                await self._decline_call(session, turn, cancelled, NOT_CONFIRMED)
            content = await self._user_content(message, images)
            session.messages.append({"role": "user", "content": content})
            return await self._run(session, turn)

    async def confirm(
        self,
        session_id: str,
        action_id: str,
        approved: bool,
        *,
        on_event: EventSink | None = None,
    ) -> AgentReply:
        session = self._sessions.get(session_id)
        if session is None:
            raise UnknownActionError("Сессия не найдена: подтверждать нечего")
        async with session.lock:
            pending = session.pending
            if pending is None or pending.action.action_id != action_id:
                raise UnknownActionError("Нет такого действия: оно уже решено или отменено")
            close_interrupted_calls(session)
            session.pending = None
            async with self._turn_scope(session, on_event) as turn:
                if approved:
                    await self._execute(
                        session, turn, pending.call_id, pending.action.tool, pending.args
                    )
                else:
                    await self._decline_call(session, turn, pending, USER_DECLINED)
                try:
                    return await self._run(session, turn)
                except LLMError:
                    # Действие уже выполнено или отклонено, а повторить confirm нельзя: человек
                    # должен узнать исход, даже если модель не смогла его пересказать
                    log.warning("Итог действия не получен: шлюз LLM недоступен")
                    text = f"{turn.steps[-1].summary}\n\n{NO_MODEL_AFTER_ACTION}"
                    return await self._answer(session, turn, text, TurnOutcome.ANSWERED)

    def artifact(self, session_id: str, name: str) -> bytes | None:
        session = self._sessions.get(session_id)
        return session.ctx.artifacts.get(name) if session else None

    # --- Сессии и ход --------------------------------------------------------

    def _session(self, session_id: str) -> Session:
        """Сессия по id; новая вытесняет самую старую, когда мест нет."""
        session = self._sessions.get(session_id)
        if session is None:
            session = Session(ctx=ToolContext(session_id=session_id))
            self._sessions[session_id] = session
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        self._sessions.move_to_end(session_id)
        return session

    @asynccontextmanager
    async def _turn_scope(
        self, session: Session, on_event: EventSink | None
    ) -> AsyncIterator[Turn]:
        """Спан, контекст логов и итоговые метрики хода — в том числе при исключении."""
        session_id = session.ctx.session_id
        turn = Turn(on_event=on_event)
        tokens = structlog.contextvars.bind_contextvars(session_id=session_id)
        attributes = {"agent.session_id": session_id}
        try:
            with telemetry.tracer().start_as_current_span(
                "agent.turn", attributes=attributes
            ) as span:
                try:
                    yield turn
                finally:
                    span.set_attribute("agent.steps", len(turn.steps))
                    span.set_attribute("agent.outcome", turn.outcome)
                    metrics.turns.add(1, {"outcome": turn.outcome})
                    log.info(
                        "Ход агента завершён",
                        extra={
                            "steps": len(turn.steps),
                            "llm_calls": turn.usage.llm_calls,
                            "prompt_tokens": turn.usage.prompt_tokens,
                            "completion_tokens": turn.usage.completion_tokens,
                            "outcome": turn.outcome,
                        },
                    )
        finally:
            structlog.contextvars.reset_contextvars(**tokens)

    async def _user_content(self, message: str, images: Sequence[bytes]) -> str:
        """Текст сообщения; картинки читает изолированный intake, в цикл идёт только его JSON."""
        if not images:
            return message
        if self._intake is None:
            return f"{message}\n\n{NO_INTAKE_NOTE}"
        findings = await self._intake.extract(images)
        return f"{message}\n\n{INTAKE_NOTE.format(findings=findings.model_dump_json())}"

    async def _run(self, session: Session, turn: Turn) -> AgentReply:
        """Цикл до max_steps обращений к модели."""
        tools = self._registry.openai_tools()
        for step in range(self._max_steps):
            await turn.emit("thinking", step=step + 1)
            completion = await self._ask(session, turn, tools=tools)
            if not completion.tool_calls:
                return await self._answer(session, turn, completion.text, TurnOutcome.ANSWERED)
            session.messages.append(assistant_message(completion))
            pending = await self._handle_calls(session, turn, completion.tool_calls)
            if pending is not None:
                return self._ask_confirmation(session, turn, completion.text, pending.action)
        return await self._summarize(session, turn)

    async def _ask(
        self,
        session: Session,
        turn: Turn,
        *,
        tools: list[dict[str, Any]] | None,
        extra: Sequence[Message] = (),
    ) -> Completion:
        trim_history(session.messages)
        messages = [{"role": "system", "content": INVESTIGATOR_SYSTEM}, *session.messages, *extra]
        completion = await self._chat_model.complete(
            messages, tools=tools, purpose=Purpose.INVESTIGATOR
        )
        turn.usage.llm_calls += 1
        turn.usage.prompt_tokens += completion.prompt_tokens
        turn.usage.completion_tokens += completion.completion_tokens
        return completion

    async def _summarize(self, session: Session, turn: Turn) -> AgentReply:
        """Шаги кончились: просим подвести итог без инструментов; не вышло — текст по шагам."""
        try:
            completion = await self._ask(
                session,
                turn,
                tools=None,
                extra=[{"role": "user", "content": SUMMARIZE_REQUEST}],
            )
            text = completion.text
        except LLMError:
            log.warning("Итог после лимита шагов не получен: шлюз LLM недоступен")
            text = ""
        if not text.strip():
            text = fallback_summary(turn.steps, self._max_steps)
        return await self._answer(session, turn, text, TurnOutcome.MAX_STEPS)

    async def _answer(
        self, session: Session, turn: Turn, text: str, outcome: TurnOutcome
    ) -> AgentReply:
        text = text.strip() or EMPTY_ANSWER
        session.messages.append({"role": "assistant", "content": text})
        turn.outcome = outcome
        await turn.emit("final", text=text)
        return self._reply(session, turn, text)

    def _ask_confirmation(
        self, session: Session, turn: Turn, model_text: str, action: PendingAction
    ) -> AgentReply:
        question = f"Требуется подтверждение: {action.summary}. Подтвердить?"
        text = f"{model_text.strip()}\n\n{question}" if model_text.strip() else question
        turn.outcome = TurnOutcome.PENDING
        return self._reply(session, turn, text, pending=action)

    def _reply(
        self, session: Session, turn: Turn, text: str, pending: PendingAction | None = None
    ) -> AgentReply:
        return AgentReply(
            session_id=session.ctx.session_id,
            text=text,
            steps=turn.steps,
            pending_action=pending,
            report_id=turn.report_id,
            artifacts=list(session.ctx.artifacts),
            usage=turn.usage,
        )

    # --- Вызовы инструментов -------------------------------------------------

    async def _handle_calls(
        self, session: Session, turn: Turn, calls: Sequence[ToolCall]
    ) -> PendingCall | None:
        """Ответить на каждый tool_call. Первое действие с подтверждением откладывается."""
        pending: PendingCall | None = None
        for call in calls:
            try:
                tool, args = self._resolve(call)
            except ToolError as exc:
                await self._fail(session, turn, call, str(exc))
                continue
            if not tool.requires_confirmation:
                await self._execute(session, turn, call.id, call.name, args)
            elif pending is None:
                pending = await self._postpone(session, turn, call, tool, args)
            else:
                await self._decline_call(
                    session,
                    turn,
                    PendingCall(self._action(tool, call, args), call.id, args),
                    POSTPONED,
                )
        return pending

    def _resolve(self, call: ToolCall) -> tuple[Tool, BaseModel]:
        """Инструмент и проверенные аргументы; ToolError — модель ошиблась именем или схемой."""
        args = self._registry.parse_arguments(call.name, call.arguments)
        tool = self._registry.get(call.name)
        if tool is None:  # pragma: no cover - parse_arguments уже отверг бы неизвестное имя
            raise ToolError(f"Инструмента {call.name} нет")
        return tool, args

    async def _postpone(
        self, session: Session, turn: Turn, call: ToolCall, tool: Tool, args: BaseModel
    ) -> PendingCall:
        pending = PendingCall(self._action(tool, call, args), call.id, args)
        session.pending = pending
        await turn.emit("pending_action", **pending.action.model_dump())
        return pending

    @staticmethod
    def _action(tool: Tool, call: ToolCall, args: BaseModel) -> PendingAction:
        return PendingAction(
            action_id=uuid.uuid4().hex,
            tool=call.name,
            arguments=args.model_dump(mode="json"),
            summary=tool.action_summary(args),
        )

    async def _execute(
        self, session: Session, turn: Turn, call_id: str, name: str, args: BaseModel
    ) -> None:
        arguments = args.model_dump(mode="json")
        await turn.emit("tool_start", tool=name, arguments=arguments)
        started = time.perf_counter()
        with telemetry.tracer().start_as_current_span(
            "agent.tool", attributes={"tool.name": name}
        ) as span:
            result = await self._registry.call(name, args, session.ctx)
            span.set_attribute("tool.ok", result.ok)
        elapsed = time.perf_counter() - started
        outcome = ToolOutcome.OK if result.ok else ToolOutcome.ERROR
        metrics.tool_calls.add(1, {"tool": name, "outcome": outcome})
        metrics.tool_duration.record(elapsed, {"tool": name})
        if result.ok:
            session.ctx.evidence.append(EvidenceItem(name, arguments, result.content))
            if "report_id" in result.content:
                turn.report_id = str(result.content["report_id"])
        else:
            log.warning("Инструмент завершился ошибкой", extra={"tool": name})
        step = StepRecord(
            tool=name,
            arguments=arguments,
            ok=result.ok,
            summary=result.summary,
            duration_ms=round(elapsed * 1000, 1),
        )
        turn.steps.append(step)
        session.messages.append(tool_message(call_id, serialize_result(result.content)))
        await turn.emit("tool_end", **step.model_dump())

    async def _fail(self, session: Session, turn: Turn, call: ToolCall, error: str) -> None:
        """Модель ошиблась с именем или аргументами: ошибка уходит ей, цикл продолжается."""
        metrics.tool_calls.add(1, {"tool": call.name, "outcome": ToolOutcome.ERROR})
        log.warning("Некорректный вызов инструмента", extra={"tool": call.name})
        step = StepRecord(tool=call.name, arguments={}, ok=False, summary=error, duration_ms=0.0)
        turn.steps.append(step)
        session.messages.append(tool_message(call.id, serialize_result({"error": error})))
        await turn.emit("tool_end", **step.model_dump())

    async def _decline_call(
        self, session: Session, turn: Turn, pending: PendingCall, reason: str
    ) -> None:
        metrics.tool_calls.add(1, {"tool": pending.action.tool, "outcome": ToolOutcome.DECLINED})
        step = StepRecord(
            tool=pending.action.tool,
            arguments=pending.action.arguments,
            ok=False,
            summary=f"Не выполнено: {reason}",
            duration_ms=0.0,
        )
        turn.steps.append(step)
        content = {"declined": True, "reason": reason}
        session.messages.append(tool_message(pending.call_id, serialize_result(content)))
        await turn.emit("tool_end", **step.model_dump())


# --- Сообщения ---------------------------------------------------------------


def assistant_message(completion: Completion) -> Message:
    """Сообщение ассистента с вызовами инструментов — в том виде, как его ждёт API."""
    return {
        "role": "assistant",
        "content": completion.text or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": valid_json_or_empty(call.arguments)},
            }
            for call in completion.tool_calls
        ],
    }


def valid_json_or_empty(raw: str) -> str:
    """Битые аргументы в историю не кладём: шлюз разбирает их при сборке промпта и отвергнет.

    Модель всё равно увидит причину в ответе инструмента (реестр сообщит, что это не JSON).
    """
    try:
        json.loads(raw)
    except json.JSONDecodeError:
        return "{}"
    return raw


def tool_message(call_id: str, content: str) -> Message:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def close_interrupted_calls(session: Session) -> None:
    """Дописать ответы на вызовы, которые остались без ответа после прерванного хода.

    Ход может оборваться посреди инструментов: клиент закрыл поток, и задачу отменили.
    Тогда в истории остаётся сообщение ассистента с tool_calls без части ответов role=tool,
    и шлюз отвергал бы каждый следующий запрос сессии. Вызов, ждущий подтверждения, не
    трогаем: ответ на него допишет confirm или отказ.
    """
    messages = session.messages
    last = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("tool_calls")), None
    )
    if last is None:
        return
    answered = {m["tool_call_id"] for m in messages[last + 1 :] if m["role"] == "tool"}
    if session.pending is not None:
        answered.add(session.pending.call_id)
    for call in messages[last]["tool_calls"]:
        if call["id"] not in answered:
            messages.append(tool_message(call["id"], serialize_result({"error": INTERRUPTED})))


def serialize_result(content: dict[str, Any]) -> str:
    """Результат инструмента для модели: JSON, обрезанный до лимита с пометкой."""
    text = json.dumps(content, ensure_ascii=False, default=str)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return (
        f"{text[:MAX_TOOL_RESULT_CHARS]}\n[результат обрезан: показано "
        f"{MAX_TOOL_RESULT_CHARS} из {len(text)} символов]"
    )


def trim_history(messages: list[Message]) -> None:
    """Оставить последние сообщения, начав с реплики пользователя.

    Резать можно только на ней: иначе в начале окажется ответ tool без сообщения
    ассистента с tool_calls, и API отвергнет запрос.
    """
    excess = len(messages) - MAX_HISTORY_MESSAGES
    if excess <= 0:
        return
    for index in range(excess, len(messages)):
        if messages[index]["role"] == "user":
            del messages[:index]
            return


def fallback_summary(steps: list[StepRecord], max_steps: int) -> str:
    """Итог без модели: что успели проверить за ход."""
    # Каждый шаг цикла делает хотя бы один вызов инструмента, так что steps не пуст
    lines = [
        f"Достигнут лимит шагов ({max_steps}), итоговый вывод модели получить не удалось.",
        "Что проверено:",
        *[f"- {step.tool}: {step.summary}" for step in steps],
    ]
    return "\n".join(lines)
