"""Терминальный REPL агента: для демонстрации и защиты без браузера.

Ввод и вывод передаются функциями, поэтому цикл тестируется без терминала.

    uv run python -m mlops_phishing.agent.cli
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable

from mlops_phishing.agent.factory import open_runtime
from mlops_phishing.agent.llm import LLMError, LLMNotConfiguredError
from mlops_phishing.agent.types import Agent, AgentEvent, AgentReply
from mlops_phishing.config import get_settings
from mlops_phishing.logging_config import setup_logging
from mlops_phishing.telemetry import setup_telemetry

# read_line(prompt) возвращает введённую строку и бросает EOFError, когда ввод кончился (как input)
ReadLine = Callable[[str], Awaitable[str]]
Write = Callable[[str], None]

PROMPT = "> "
CONFIRM_PROMPT = "Подтвердить? [y/N] "
YES = {"y", "yes", "д", "да"}
HELP = "Команды: /new - новая сессия, /exit - выход. Остальное - сообщение агенту."


def printer(write: Write) -> Callable[[AgentEvent], Awaitable[None]]:
    """Печатать шаги по мере выполнения: видно, что агент делает, а не только итог."""

    async def on_event(event: AgentEvent) -> None:
        data = event.data
        if event.kind == "tool_start":
            write(f"  -> {data['tool']}({data['arguments']})")
        elif event.kind == "tool_end":
            mark = "ok" if data["ok"] else "ошибка"
            write(f"     {mark}: {data['summary']} ({data['duration_ms']:.0f} мс)")

    return on_event


def describe_reply(reply: AgentReply) -> str:
    lines = [f"\n{reply.text}"]
    if reply.report_id:
        lines.append(f"Отчёт сохранён: {reply.report_id}")
    usage = reply.usage
    tokens = f"{usage.prompt_tokens}+{usage.completion_tokens}"
    lines.append(f"[LLM-вызовов: {usage.llm_calls}, токенов: {tokens}]")
    return "\n".join(lines)


async def resolve_pending(
    agent: Agent, reply: AgentReply, *, read_line: ReadLine, write: Write
) -> AgentReply:
    """Пока агент просит подтверждения, спрашивать человека: решает он, а не модель."""
    on_event = printer(write)
    while reply.pending_action is not None:
        write(f"\n{reply.text}")
        answer = await read_line(CONFIRM_PROMPT)
        approved = answer.strip().lower() in YES
        reply = await agent.confirm(
            reply.session_id, reply.pending_action.action_id, approved, on_event=on_event
        )
    return reply


async def run_cli(agent: Agent, *, read_line: ReadLine, write: Write) -> None:
    """REPL: сообщение -> шаги -> ответ; /new — новая сессия, /exit — выход."""
    session_id = uuid.uuid4().hex
    write(f"Аналитик фишинга. Отправьте ссылку для проверки. {HELP}")
    while True:
        try:
            line = (await read_line(PROMPT)).strip()
        except EOFError:
            return
        if not line:
            continue
        if line == "/exit":
            return
        if line == "/new":
            session_id = uuid.uuid4().hex
            write("Новая сессия.")
            continue
        try:
            reply = await agent.chat(session_id, line, on_event=printer(write))
            reply = await resolve_pending(agent, reply, read_line=read_line, write=write)
        except LLMError as exc:
            write(f"Ошибка LLM: {exc}")
            continue
        except EOFError:
            return
        write(describe_reply(reply))


async def read_stdin(prompt: str) -> str:
    """input() в потоке: ожидание ввода не блокирует event loop."""
    return await asyncio.to_thread(input, prompt)


async def run_terminal() -> None:
    settings = get_settings()
    # В терминале диалог важнее журнала: показываем только предупреждения и ошибки
    setup_logging("WARNING", "agent", settings.environment)
    telemetry = setup_telemetry("agent")
    runtime = await open_runtime(settings)
    try:
        await run_cli(runtime.agent, read_line=read_stdin, write=print)
    finally:
        await runtime.aclose()
        telemetry.shutdown()


def main() -> None:
    try:
        asyncio.run(run_terminal())
    except LLMNotConfiguredError as exc:
        raise SystemExit(str(exc)) from exc
    except KeyboardInterrupt:
        # Ctrl+C — обычный выход из диалога, а не ошибка
        return


if __name__ == "__main__":
    main()
