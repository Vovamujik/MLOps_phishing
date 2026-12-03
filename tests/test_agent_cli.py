"""REPL агента: команды, печать шагов, подтверждение действий человеком."""

from collections.abc import Sequence

from mlops_phishing.agent.cli import printer, run_cli
from mlops_phishing.agent.llm import LLMError
from mlops_phishing.agent.types import (
    AgentEvent,
    AgentReply,
    EventSink,
    PendingAction,
    Usage,
)


class FakeAgent:
    def __init__(self, *replies: AgentReply | Exception) -> None:
        self.replies = list(replies)
        self.chats: list[tuple[str, str]] = []
        self.confirms: list[tuple[str, str, bool]] = []

    def _next(self) -> AgentReply:
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def chat(
        self,
        session_id: str,
        message: str,
        *,
        images: Sequence[bytes] = (),
        on_event: EventSink | None = None,
    ) -> AgentReply:
        self.chats.append((session_id, message))
        if on_event is not None:
            await on_event(AgentEvent(kind="thinking", data={"step": 1}))
            await on_event(
                AgentEvent(kind="tool_start", data={"tool": "score_url", "arguments": {"url": "x"}})
            )
            await on_event(
                AgentEvent(
                    kind="tool_end",
                    data={
                        "tool": "score_url",
                        "ok": True,
                        "summary": "p=0.97",
                        "duration_ms": 12.4,
                    },
                )
            )
        return self._next()

    async def confirm(
        self,
        session_id: str,
        action_id: str,
        approved: bool,
        *,
        on_event: EventSink | None = None,
    ) -> AgentReply:
        self.confirms.append((session_id, action_id, approved))
        return self._next()

    def artifact(self, session_id: str, name: str) -> bytes | None:
        return None


def answer(session: str = "s", text: str = "Готово", **fields: object) -> AgentReply:
    return AgentReply(
        session_id=session, text=text, usage=Usage(llm_calls=2, prompt_tokens=30), **fields
    )


def pending(session: str = "s") -> AgentReply:
    action = PendingAction(
        action_id="act-1",
        tool="add_to_blocklist",
        arguments={"host": "evil.test"},
        summary="Блок evil.test",
    )
    return AgentReply(session_id=session, text="Подтвердить блок?", pending_action=action)


async def run(agent: FakeAgent, *lines: str) -> list[str]:
    inputs = iter(lines)
    output: list[str] = []

    async def read_line(prompt: str) -> str:
        output.append(prompt)
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    await run_cli(agent, read_line=read_line, write=output.append)
    return output


async def test_prints_steps_answer_and_usage() -> None:
    agent = FakeAgent(answer(text="Вердикт: phishing", report_id="rep-9"))

    output = await run(agent, "проверь http://x.test")

    text = "\n".join(output)
    assert "-> score_url" in text
    assert "ok: p=0.97 (12 мс)" in text
    assert "Вердикт: phishing" in text
    assert "Отчёт сохранён: rep-9" in text
    assert "LLM-вызовов: 2" in text
    assert agent.chats[0][1] == "проверь http://x.test"


async def test_blank_lines_are_skipped() -> None:
    agent = FakeAgent(answer())

    output = await run(agent, "", "   ", "проверь")

    assert len(agent.chats) == 1
    assert "-> score_url" in "\n".join(output)


async def test_new_starts_another_session_and_exit_stops() -> None:
    agent = FakeAgent(answer(), answer())

    output = await run(agent, "первое", "/new", "второе", "/exit", "не дойдёт")

    first, second = agent.chats
    assert first[0] != second[0]
    assert "Новая сессия." in output
    assert len(agent.chats) == 2


async def test_same_session_between_messages() -> None:
    agent = FakeAgent(answer(), answer())

    await run(agent, "раз", "два")

    assert agent.chats[0][0] == agent.chats[1][0]


async def test_pending_action_asks_human_and_confirms_on_yes() -> None:
    agent = FakeAgent(pending(), answer(text="Заблокировано"))

    output = await run(agent, "заблокируй evil.test", "y")

    assert agent.confirms == [("s", "act-1", True)]
    assert "Подтвердить? [y/N] " in output
    assert "Заблокировано" in "\n".join(output)


async def test_pending_action_is_declined_by_default() -> None:
    agent = FakeAgent(pending(), answer(text="Не блокирую"))

    await run(agent, "заблокируй", "")

    assert agent.confirms == [("s", "act-1", False)]


async def test_gateway_error_is_printed_and_session_continues() -> None:
    agent = FakeAgent(LLMError("Шлюз LLM недоступен"), answer(text="Снова ок"))

    output = await run(agent, "первое", "второе")

    text = "\n".join(output)
    assert "Ошибка LLM: Шлюз LLM недоступен" in text
    assert "Снова ок" in text


async def test_eof_during_confirmation_ends_session_without_confirming() -> None:
    agent = FakeAgent(pending())

    await run(agent, "заблокируй")

    assert agent.confirms == []


async def test_failed_step_is_marked_as_error() -> None:
    output: list[str] = []
    on_event = printer(output.append)

    await on_event(
        AgentEvent(
            kind="tool_end",
            data={
                "tool": "domain_info",
                "ok": False,
                "summary": "RDAP недоступен",
                "duration_ms": 5,
            },
        )
    )
    await on_event(AgentEvent(kind="final", data={"text": "x"}))

    assert output == ["     ошибка: RDAP недоступен (5 мс)"]
