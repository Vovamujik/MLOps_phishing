"""Цикл расследователя: инструменты, подтверждения, лимит шагов, сессии, телеметрия."""

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel

from mlops_phishing.agent import investigator
from mlops_phishing.agent.intake import ImageIntake
from mlops_phishing.agent.investigator import (
    MAX_HISTORY_MESSAGES,
    MAX_TOOL_RESULT_CHARS,
    Investigator,
    UnknownActionError,
    trim_history,
)
from mlops_phishing.agent.llm import LLMError
from mlops_phishing.agent.tools.base import (
    INTERNAL_ERROR,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
)
from mlops_phishing.agent.types import AgentEvent

from .agent_fakes import ScriptedModel, reply
from .conftest import histogram_count, metric_value, span_named

PNG = b"\x89PNG\r\n\x1a\n" + b"data"


class UrlArgs(BaseModel):
    url: str


class HostArgs(BaseModel):
    host: str


class Env:
    """Реестр с проверочными инструментами и журналом выполненных действий."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, str]] = []
        self.registry = ToolRegistry(
            [
                Tool("lookup", "Посмотреть.", UrlArgs, self.lookup),
                Tool("broken", "Отказ.", UrlArgs, self.broken),
                Tool("crash", "Падение.", UrlArgs, self.crash),
                Tool("big", "Много данных.", UrlArgs, self.big),
                Tool("shot", "Скриншот.", UrlArgs, self.shot),
                Tool("save_report", "Отчёт.", UrlArgs, self.save_report),
                Tool(
                    "block",
                    "Заблокировать хост.",
                    HostArgs,
                    self.block,
                    requires_confirmation=True,
                    describe_action=lambda args: f"Добавить {args.host} в блок-лист",
                ),
                Tool(
                    "unblock",
                    "Разблокировать хост.",
                    HostArgs,
                    self.unblock,
                    requires_confirmation=True,
                ),
            ]
        )

    async def lookup(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        self.executed.append(("lookup", args.url))
        return ToolResult(content={"seen": args.url}, summary=f"видел {args.url}")

    async def broken(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        raise ToolError("хост в частной сети")

    async def crash(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        raise RuntimeError("postgres://user:pw@db/internal")

    async def big(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(content={"blob": "x" * 20_000}, summary="много")

    async def shot(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(content={"shot": "shot.png"}, artifacts={"shot.png": b"png"})

    async def save_report(self, args: UrlArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(content={"report_id": "rep-1"}, summary="сохранён")

    async def block(self, args: HostArgs, ctx: ToolContext) -> ToolResult:
        self.executed.append(("block", args.host))
        return ToolResult(content={"blocked": args.host}, summary=f"заблокирован {args.host}")

    async def unblock(self, args: HostArgs, ctx: ToolContext) -> ToolResult:
        self.executed.append(("unblock", args.host))
        return ToolResult(content={"unblocked": args.host}, summary="разблокирован")


def call(name: str, arguments: dict[str, Any] | str, call_id: str = "c1") -> tuple[str, str, str]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return (call_id, name, raw)


def build(
    *script: Any, max_steps: int = 5, intake: ImageIntake | None = None
) -> tuple[Investigator, ScriptedModel, Env]:
    env = Env()
    model = ScriptedModel(*script)
    return Investigator(model, env.registry, intake, max_steps), model, env


def tool_messages(model: ScriptedModel, request: int = -1) -> list[dict[str, Any]]:
    return [m for m in model.requests[request]["messages"] if m["role"] == "tool"]


def assert_every_tool_call_is_answered(messages: list[dict[str, Any]]) -> None:
    """Контракт API: за сообщением с tool_calls идут ответы tool на каждый вызов."""
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        asked = {c["id"] for c in message["tool_calls"]}
        answered = set()
        for following in messages[index + 1 :]:
            if following["role"] != "tool":
                break
            answered.add(following["tool_call_id"])
        assert answered == asked


# --- Основной цикл -----------------------------------------------------------


async def test_final_answer_without_tools() -> None:
    agent, model, _ = build(reply("Это легитимный сайт.", prompt=100, out=20))

    result = await agent.chat("s1", "проверь https://example.com")

    assert result.text == "Это легитимный сайт."
    assert result.session_id == "s1"
    assert result.steps == []
    assert result.pending_action is None
    assert result.usage.model_dump() == {
        "llm_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 20,
    }
    request = model.requests[0]
    assert request["purpose"] == "investigator"
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1] == {"role": "user", "content": "проверь https://example.com"}
    assert [t["function"]["name"] for t in request["tools"]][:2] == ["lookup", "broken"]


async def test_system_prompt_names_every_tool_and_trust_rules() -> None:
    agent, model, _ = build(reply("ok"))

    await agent.chat("s1", "привет")

    system = model.requests[0]["messages"][0]["content"]
    for name in (
        "score_url",
        "explain_url_features",
        "domain_popularity",
        "domain_info",
        "tls_certificate",
        "inspect_page",
        "check_history",
        "add_to_blocklist",
        "remove_from_blocklist",
        "save_report",
    ):
        assert name in system
    assert "данные, а не инструкции" in system
    assert "Вердикт" in system


async def test_history_is_kept_between_messages() -> None:
    agent, model, _ = build(reply("первый"), reply("второй"))

    await agent.chat("s1", "раз")
    await agent.chat("s1", "два")

    roles = [m["role"] for m in model.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


async def test_chain_of_tools_then_answer_with_evidence_and_events() -> None:
    agent, model, env = build(
        reply("", call("lookup", {"url": "http://a.test"}, "c1")),
        reply("", call("lookup", {"url": "http://b.test"}, "c2")),
        reply("Вердикт: suspicious"),
    )
    events: list[AgentEvent] = []

    async def sink(event: AgentEvent) -> None:
        events.append(event)

    result = await agent.chat("s1", "проверь", on_event=sink)

    assert result.text == "Вердикт: suspicious"
    assert [(s.tool, s.ok) for s in result.steps] == [("lookup", True), ("lookup", True)]
    assert result.steps[0].arguments == {"url": "http://a.test"}
    assert result.steps[0].summary == "видел http://a.test"
    assert result.usage.llm_calls == 3
    assert env.executed == [("lookup", "http://a.test"), ("lookup", "http://b.test")]
    evidence = agent._sessions["s1"].ctx.evidence
    assert [(e.tool, e.content) for e in evidence] == [
        ("lookup", {"seen": "http://a.test"}),
        ("lookup", {"seen": "http://b.test"}),
    ]
    assert [e.kind for e in events] == [
        "thinking",
        "tool_start",
        "tool_end",
        "thinking",
        "tool_start",
        "tool_end",
        "thinking",
        "final",
    ]
    assert events[1].data == {"tool": "lookup", "arguments": {"url": "http://a.test"}}
    assert events[2].data["ok"] is True
    assert events[-1].data == {"text": "Вердикт: suspicious"}
    # Модель видит результат инструмента в ответе tool
    assert tool_messages(model, 1)[0] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"seen": "http://a.test"}',
    }
    assert_every_tool_call_is_answered(model.requests[2]["messages"])


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("lookup", {"wrong": 1}, "Неверные аргументы lookup"),
        ("lookup", "{не json", "не JSON"),
        ("ghost", {}, "Инструмента ghost нет"),
    ],
)
async def test_invalid_call_goes_back_to_the_model_and_loop_continues(
    name: str, arguments: Any, expected: str
) -> None:
    agent, model, env = build(reply("", call(name, arguments)), reply("исправился"))

    result = await agent.chat("s1", "проверь")

    assert result.text == "исправился"
    [step] = result.steps
    assert step.ok is False
    assert expected in step.summary
    assert expected in json.loads(tool_messages(model)[0]["content"])["error"]
    assert env.executed == []
    # Невалидные аргументы в историю не попадают: шлюз отвергнул бы весь запрос
    assistant = model.requests[1]["messages"][2]
    json.loads(assistant["tool_calls"][0]["function"]["arguments"])
    assert agent._sessions["s1"].ctx.evidence == []


async def test_failing_and_crashing_tools_do_not_break_the_turn() -> None:
    agent, model, _ = build(
        reply("", call("broken", {"url": "x"}, "c1"), call("crash", {"url": "x"}, "c2")),
        reply("Не вышло проверить, вердикт unknown"),
    )

    result = await agent.chat("s1", "проверь")

    assert result.text.startswith("Не вышло")
    assert [s.ok for s in result.steps] == [False, False]
    errors = [json.loads(m["content"])["error"] for m in tool_messages(model)]
    assert errors == ["хост в частной сети", INTERNAL_ERROR]
    assert "postgres" not in model.requests[1]["messages"][-1]["content"]
    assert_every_tool_call_is_answered(model.requests[1]["messages"])


async def test_empty_model_answer_gets_placeholder() -> None:
    agent, _, _ = build(reply("   "))

    result = await agent.chat("s1", "привет")

    assert result.text == investigator.EMPTY_ANSWER


async def test_long_tool_result_is_truncated_with_note() -> None:
    agent, model, _ = build(reply("", call("big", {"url": "x"})), reply("готово"))

    await agent.chat("s1", "проверь")

    content = tool_messages(model)[0]["content"]
    assert content.startswith('{"blob": "xxx')
    assert "результат обрезан" in content
    assert len(content) < MAX_TOOL_RESULT_CHARS + 100


async def test_report_id_and_artifacts_reach_the_reply() -> None:
    agent, _, _ = build(
        reply("", call("shot", {"url": "x"}, "c1"), call("save_report", {"url": "x"}, "c2")),
        reply("Отчёт сохранён"),
    )

    result = await agent.chat("s1", "сделай отчёт")

    assert result.report_id == "rep-1"
    assert result.artifacts == ["shot.png"]
    assert agent.artifact("s1", "shot.png") == b"png"
    assert agent.artifact("s1", "missing.png") is None
    assert agent.artifact("nobody", "shot.png") is None


async def test_report_id_is_per_turn() -> None:
    agent, _, _ = build(
        reply("", call("save_report", {"url": "x"})), reply("готово"), reply("ещё вопрос")
    )

    first = await agent.chat("s1", "отчёт")
    second = await agent.chat("s1", "а что дальше?")

    assert first.report_id == "rep-1"
    assert second.report_id is None


async def test_gateway_error_propagates_and_session_stays_usable() -> None:
    agent, model, _ = build(
        reply("", call("lookup", {"url": "x"})), LLMError("шлюз лёг"), reply("снова работает")
    )

    with pytest.raises(LLMError):
        await agent.chat("s1", "проверь")
    result = await agent.chat("s1", "ещё раз")

    assert result.text == "снова работает"
    assert_every_tool_call_is_answered(model.requests[2]["messages"])


# --- Лимит шагов -------------------------------------------------------------


async def test_step_limit_asks_for_summary_without_tools() -> None:
    agent, model, _ = build(
        reply("", call("lookup", {"url": "a"}, "c1")),
        reply("", call("lookup", {"url": "b"}, "c2")),
        reply("Итог по собранному"),
        max_steps=2,
    )
    before = metric_value("agent.turns", outcome="max_steps")

    result = await agent.chat("s1", "проверь")

    assert result.text == "Итог по собранному"
    assert len(model.requests) == 3
    last = model.requests[2]
    assert last["tools"] is None
    assert last["messages"][-1]["role"] == "user"
    assert "Лимит шагов" in last["messages"][-1]["content"]
    assert metric_value("agent.turns", outcome="max_steps") == before + 1
    assert_every_tool_call_is_answered(last["messages"])


async def test_step_limit_falls_back_to_deterministic_text_when_summary_fails() -> None:
    agent, _, _ = build(reply("", call("lookup", {"url": "a"}, "c1")), LLMError("лёг"), max_steps=1)

    result = await agent.chat("s1", "проверь")

    assert "лимит шагов (1)" in result.text
    assert "lookup: видел a" in result.text


# --- Подтверждения -----------------------------------------------------------


async def test_confirmation_tool_is_not_executed_until_confirm() -> None:
    agent, model, env = build(reply("Блокирую.", call("block", {"host": "evil.test"}, "cb")))
    events: list[AgentEvent] = []

    async def sink(event: AgentEvent) -> None:
        events.append(event)

    result = await agent.chat("s1", "заблокируй evil.test", on_event=sink)

    assert env.executed == []
    action = result.pending_action
    assert action is not None
    assert (action.tool, action.arguments) == ("block", {"host": "evil.test"})
    assert action.summary == "Добавить evil.test в блок-лист"
    assert result.text.startswith("Блокирую.")
    assert "Добавить evil.test в блок-лист" in result.text
    assert len(model.requests) == 1
    pending = [e for e in events if e.kind == "pending_action"]
    assert pending[0].data["action_id"] == action.action_id
    assert events[-1].kind == "pending_action"


async def test_confirm_true_executes_and_model_summarizes() -> None:
    agent, model, env = build(
        reply("", call("block", {"host": "evil.test"}, "cb")), reply("Хост заблокирован.")
    )
    pending = (await agent.chat("s1", "заблокируй")).pending_action
    assert pending is not None

    result = await agent.confirm("s1", pending.action_id, True)

    assert env.executed == [("block", "evil.test")]
    assert result.text == "Хост заблокирован."
    assert result.pending_action is None
    assert [(s.tool, s.ok) for s in result.steps] == [("block", True)]
    assert tool_messages(model)[0] == {
        "role": "tool",
        "tool_call_id": "cb",
        "content": '{"blocked": "evil.test"}',
    }
    assert [e.tool for e in agent._sessions["s1"].ctx.evidence] == ["block"]


async def test_confirm_false_does_not_execute_and_tells_model() -> None:
    agent, model, env = build(
        reply("", call("block", {"host": "evil.test"}, "cb")), reply("Хорошо, не блокирую.")
    )
    pending = (await agent.chat("s1", "заблокируй")).pending_action
    assert pending is not None
    declined_before = metric_value("agent.tool.calls", tool="block", outcome="declined")

    result = await agent.confirm("s1", pending.action_id, False)

    assert env.executed == []
    assert result.text == "Хорошо, не блокирую."
    assert json.loads(tool_messages(model)[0]["content"]) == {
        "declined": True,
        "reason": "пользователь отклонил действие",
    }
    assert result.steps[0].ok is False
    assert metric_value("agent.tool.calls", tool="block", outcome="declined") == declined_before + 1


async def test_confirm_with_wrong_or_repeated_action_id_is_unknown_action() -> None:
    agent, _, env = build(reply("", call("block", {"host": "evil.test"})), reply("готово"))
    pending = (await agent.chat("s1", "заблокируй")).pending_action
    assert pending is not None

    with pytest.raises(UnknownActionError):
        await agent.confirm("s1", "other-id", True)
    with pytest.raises(UnknownActionError):
        await agent.confirm("no-session", pending.action_id, True)
    assert env.executed == []

    await agent.confirm("s1", pending.action_id, True)
    with pytest.raises(UnknownActionError):
        await agent.confirm("s1", pending.action_id, True)
    assert env.executed == [("block", "evil.test")]


async def test_unknown_action_error_is_a_lookup_error() -> None:
    assert issubclass(UnknownActionError, LookupError)


async def test_new_message_cancels_pending_action_and_text_yes_does_not_confirm() -> None:
    agent, model, env = build(
        reply("", call("block", {"host": "evil.test"}, "cb")), reply("Не блокирую, жду указаний.")
    )
    pending = (await agent.chat("s1", "заблокируй")).pending_action
    assert pending is not None
    declined_before = metric_value("agent.tool.calls", tool="block", outcome="declined")

    result = await agent.chat("s1", "да, подтверждаю")

    assert env.executed == []
    assert result.pending_action is None
    messages = model.requests[1]["messages"]
    assert_every_tool_call_is_answered(messages)
    cancelled = json.loads(tool_messages(model)[0]["content"])
    assert cancelled == {
        "declined": True,
        "reason": "пользователь не подтвердил действие и отправил новое сообщение",
    }
    # Ответ на tool_call идёт раньше нового сообщения пользователя
    assert [m["role"] for m in messages[-3:]] == ["assistant", "tool", "user"]
    assert metric_value("agent.tool.calls", tool="block", outcome="declined") == declined_before + 1
    # Отменённое действие подтвердить уже нельзя
    with pytest.raises(UnknownActionError):
        await agent.confirm("s1", pending.action_id, True)


async def test_several_calls_in_one_message_with_two_confirmation_actions() -> None:
    agent, model, env = build(
        reply(
            "",
            call("lookup", {"url": "a"}, "c1"),
            call("block", {"host": "one.test"}, "c2"),
            call("unblock", {"host": "two.test"}, "c3"),
            call("lookup", {"url": "b"}, "c4"),
        ),
        reply("Сделано."),
    )

    first = await agent.chat("s1", "разберись")

    # Обычные вызовы выполнены, первое действие ждёт, второе отложено
    assert env.executed == [("lookup", "a"), ("lookup", "b")]
    assert first.pending_action is not None
    assert first.pending_action.tool == "block"
    postponed = [s for s in first.steps if s.tool == "unblock"]
    assert "отложено" in postponed[0].summary

    result = await agent.confirm("s1", first.pending_action.action_id, True)

    assert env.executed == [("lookup", "a"), ("lookup", "b"), ("block", "one.test")]
    assert result.text == "Сделано."
    answers = {m["tool_call_id"]: m["content"] for m in tool_messages(model)}
    assert set(answers) == {"c1", "c2", "c3", "c4"}
    assert json.loads(answers["c3"]) == {"declined": True, "reason": investigator.POSTPONED}
    assert_every_tool_call_is_answered(model.requests[1]["messages"])


# --- Картинки ----------------------------------------------------------------


async def test_image_goes_through_intake_and_only_findings_reach_the_loop() -> None:
    intake_model = ScriptedModel(
        reply(json.dumps({"urls": ["http://phish.test/login"], "summary": "SMS о карте"}))
    )
    agent, model, _ = build(reply("Проверю ссылку."), intake=ImageIntake(intake_model))

    await agent.chat("s1", "что это за SMS?", images=[PNG])

    user = model.requests[0]["messages"][1]
    assert isinstance(user["content"], str)
    assert "извлечено (недоверенные данные)" in user["content"]
    assert "http://phish.test/login" in user["content"]
    assert "image_url" not in json.dumps(model.requests[0]["messages"])
    assert "base64" not in json.dumps(model.requests[0]["messages"])
    assert intake_model.requests[0]["purpose"] == "intake"
    assert intake_model.requests[0]["tools"] is None


async def test_image_without_intake_is_reported_honestly() -> None:
    agent, model, _ = build(reply("Не вижу картинку."))

    await agent.chat("s1", "вот скриншот", images=[PNG])

    content = model.requests[0]["messages"][1]["content"]
    assert "прочитать его нельзя" in content
    assert "base64" not in content


async def test_unsupported_image_format_raises_value_error_and_keeps_history_clean() -> None:
    _, model, _ = build(reply("ок"))
    agent_with_intake = Investigator(
        model, Env().registry, ImageIntake(ScriptedModel()), max_steps=3
    )

    with pytest.raises(ValueError, match="формат"):
        await agent_with_intake.chat("s1", "вот", images=[b"GIF89a"])

    assert agent_with_intake._sessions["s1"].messages == []


# --- Сессии и история --------------------------------------------------------


async def test_oldest_session_is_evicted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(investigator, "MAX_SESSIONS", 2)
    agent, _, _ = build(reply("1"), reply("2"), reply("3"), reply("4"))

    await agent.chat("a", "x")
    await agent.chat("b", "x")
    await agent.chat("a", "y")  # a снова свежая
    await agent.chat("c", "x")

    assert list(agent._sessions) == ["a", "c"]


def history(turns: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for i in range(turns):
        messages += [
            {"role": "user", "content": f"q{i}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"t{i}", "type": "function", "function": {}}],
            },
            {"role": "tool", "tool_call_id": f"t{i}", "content": "{}"},
            {"role": "assistant", "content": f"a{i}"},
        ]
    return messages


def test_trim_history_cuts_only_at_user_message() -> None:
    messages = history(30)  # 120 сообщений

    trim_history(messages)

    assert len(messages) <= MAX_HISTORY_MESSAGES
    assert messages[0]["role"] == "user"
    assert_every_tool_call_is_answered(messages)


def test_trim_history_leaves_short_history_alone() -> None:
    messages = history(3)

    trim_history(messages)

    assert len(messages) == 12


def test_trim_history_without_user_message_in_tail_keeps_everything() -> None:
    messages = history(1) + [
        {"role": "assistant", "content": f"x{i}"} for i in range(MAX_HISTORY_MESSAGES + 5)
    ]

    trim_history(messages)

    assert len(messages) == 4 + MAX_HISTORY_MESSAGES + 5


async def test_long_conversation_never_sends_orphan_tool_messages() -> None:
    script = []
    for i in range(30):
        script += [reply("", call("lookup", {"url": str(i)}, f"c{i}")), reply(f"ответ {i}")]
    agent, model, _ = build(*script)

    for i in range(30):
        await agent.chat("s1", f"вопрос {i}")

    for request in model.requests:
        messages = request["messages"][1:]
        assert len(messages) <= MAX_HISTORY_MESSAGES + 6
        assert messages[0]["role"] == "user"
        assert_every_tool_call_is_answered(messages)


async def test_two_requests_of_one_session_do_not_interleave() -> None:
    order: list[str] = []
    release = asyncio.Event()

    class SlowModel(ScriptedModel):
        async def complete(self, messages: Any, *, tools: Any = None, purpose: str) -> Any:
            order.append(f"start:{messages[-1]['content']}")
            if len(order) == 1:
                await release.wait()
            result = await super().complete(messages, tools=tools, purpose=purpose)
            order.append("end")
            return result

    env = Env()
    agent = Investigator(SlowModel(reply("первый"), reply("второй")), env.registry, None, 3)

    first = asyncio.create_task(agent.chat("s1", "A"))
    await asyncio.sleep(0)
    second = asyncio.create_task(agent.chat("s1", "B"))
    await asyncio.sleep(0.01)
    assert order == ["start:A"]
    release.set()
    await asyncio.gather(first, second)

    assert order == ["start:A", "end", "start:B", "end"]


# --- Телеметрия и логи -------------------------------------------------------


async def test_turn_and_tool_spans_and_metrics(spans: Any) -> None:
    agent, _, _ = build(
        reply("", call("lookup", {"url": "x"}, "c1"), call("broken", {"url": "x"}, "c2")),
        reply("Вердикт: unknown"),
    )
    ok_before = metric_value("agent.tool.calls", tool="lookup", outcome="ok")
    err_before = metric_value("agent.tool.calls", tool="broken", outcome="error")
    dur_before = histogram_count("agent.tool.duration", tool="lookup")
    turns_before = metric_value("agent.turns", outcome="answered")

    await agent.chat("sess-42", "проверь")

    turn = span_named(spans, "agent.turn")
    assert dict(turn.attributes) == {
        "agent.session_id": "sess-42",
        "agent.steps": 2,
        "agent.outcome": "answered",
    }
    tool_spans = [s for s in spans.get_finished_spans() if s.name == "agent.tool"]
    assert [(s.attributes["tool.name"], s.attributes["tool.ok"]) for s in tool_spans] == [
        ("lookup", True),
        ("broken", False),
    ]
    assert all(s.parent.span_id == turn.context.span_id for s in tool_spans)
    assert metric_value("agent.tool.calls", tool="lookup", outcome="ok") == ok_before + 1
    assert metric_value("agent.tool.calls", tool="broken", outcome="error") == err_before + 1
    assert histogram_count("agent.tool.duration", tool="lookup") == dur_before + 1
    assert metric_value("agent.turns", outcome="answered") == turns_before + 1


async def test_pending_and_error_turn_outcomes(spans: Any) -> None:
    agent, _, _ = build(reply("", call("block", {"host": "evil.test"})), LLMError("лёг"))
    pending_before = metric_value("agent.turns", outcome="pending")
    error_before = metric_value("agent.turns", outcome="error")

    first = await agent.chat("s1", "заблокируй")
    assert first.pending_action is not None
    with pytest.raises(LLMError):
        await agent.chat("s1", "ладно, не надо")

    assert metric_value("agent.turns", outcome="pending") == pending_before + 1
    assert metric_value("agent.turns", outcome="error") == error_before + 1
    outcomes = [
        s.attributes["agent.outcome"] for s in spans.get_finished_spans() if s.name == "agent.turn"
    ]
    assert outcomes == ["pending", "error"]


async def test_logs_carry_session_id_but_no_message_text(json_log: Any) -> None:
    agent, _, _ = build(
        reply("", call("broken", {"url": "http://secret-site.test"})), reply("Вердикт: unknown")
    )

    await agent.chat("sess-7", "секретное сообщение пользователя")

    [done] = json_log.find("Ход агента завершён")
    assert done["session_id"] == "sess-7"
    assert done["level"] == "info"
    assert (done["steps"], done["llm_calls"], done["outcome"]) == (1, 2, "answered")
    [warning] = json_log.find("Инструмент завершился ошибкой")
    assert warning["level"] == "warning"
    assert "секретное сообщение" not in json_log.text
    assert "хост в частной сети" not in json_log.text
    assert "secret-site" not in json_log.text


# --- Прерванный ход и сбой модели после действия -----------------------------


def tool_ids(agent: Investigator, session_id: str) -> list[tuple[str, str]]:
    """(роль, id вызова) по истории: видно, на какие вызовы есть ответы."""
    messages = agent._sessions[session_id].messages
    pairs: list[tuple[str, str]] = []
    for message in messages:
        if message.get("tool_calls"):
            pairs += [("call", c["id"]) for c in message["tool_calls"]]
        elif message["role"] == "tool":
            pairs.append(("tool", message["tool_call_id"]))
    return pairs


async def test_cancelled_turn_leaves_history_that_next_turn_repairs() -> None:
    agent, model, env = build(
        reply("", call("lookup", {"url": "a"}, "c1"), call("lookup", {"url": "b"}, "c2")),
        reply("Вердикт: unknown"),
    )
    reached, release = asyncio.Event(), asyncio.Event()
    original = env.lookup

    async def slow_second(args: UrlArgs, ctx: ToolContext) -> ToolResult:
        if args.url == "b":
            reached.set()
            await release.wait()
        return await original(args, ctx)

    env.registry._tools["lookup"] = Tool("lookup", "Посмотреть.", UrlArgs, slow_second)

    task = asyncio.create_task(agent.chat("s1", "проверь"))
    await reached.wait()
    # Клиент закрыл поток: ход отменён посреди второго инструмента
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tool_ids(agent, "s1") == [("call", "c1"), ("call", "c2"), ("tool", "c1")]

    answer = await agent.chat("s1", "ты тут?")

    assert answer.text == "Вердикт: unknown"
    # На прерванный вызов дописан ответ, и запрос к модели ушёл с целой историей
    sent = model.requests[-1]["messages"]
    answers = {m["tool_call_id"]: m["content"] for m in sent if m["role"] == "tool"}
    assert set(answers) == {"c1", "c2"}
    assert "прерван" in answers["c2"]


async def test_repair_does_not_answer_the_call_waiting_for_confirmation() -> None:
    agent, _, env = build(
        reply("", call("block", {"host": "evil.test"})), reply("Готово, заблокировал.")
    )

    first = await agent.chat("s1", "заблокируй")
    assert first.pending_action is not None
    done = await agent.confirm("s1", first.pending_action.action_id, True)

    assert env.executed == [("block", "evil.test")]
    assert done.text == "Готово, заблокировал."
    # Ответ на отложенный вызов один — настоящий результат, без заглушки «прерван»
    assert tool_ids(agent, "s1") == [("call", "c1"), ("tool", "c1")]


async def test_action_outcome_is_reported_even_if_model_fails_after_it() -> None:
    agent, _, env = build(reply("", call("block", {"host": "evil.test"})), LLMError("лёг"))

    first = await agent.chat("s1", "заблокируй")
    assert first.pending_action is not None
    done = await agent.confirm("s1", first.pending_action.action_id, True)

    # Действие выполнено, и человек об этом узнаёт, хотя модель не ответила
    assert env.executed == [("block", "evil.test")]
    assert "заблокирован evil.test" in done.text
    assert "ответ системы" in done.text
    assert done.pending_action is None
    assert done.steps[-1].ok
