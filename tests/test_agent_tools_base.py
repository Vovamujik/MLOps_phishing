"""Реестр инструментов агента: схема для модели, проверка аргументов, вызов без исключений."""

import pytest
from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import (
    INTERNAL_ERROR,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
)


class EchoArgs(BaseModel):
    url: str = Field(description="Что вернуть.")
    times: int = Field(default=1, ge=1, le=3)


async def echo(args: EchoArgs, ctx: ToolContext) -> ToolResult:
    return ToolResult(
        content={"echo": [args.url] * args.times},
        summary="ok",
        artifacts={"shot": b"png"},
    )


async def refuse(args: EchoArgs, ctx: ToolContext) -> ToolResult:
    raise ToolError("хост в частной сети")


async def crash(args: EchoArgs, ctx: ToolContext) -> ToolResult:
    raise RuntimeError("postgres://user:secret@db/internal")


def make_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            Tool("echo", "Вернуть URL.", EchoArgs, echo),
            Tool("refuse", "Отказать.", EchoArgs, refuse),
            Tool("crash", "Упасть.", EchoArgs, crash),
            Tool(
                "block",
                "Заблокировать.",
                EchoArgs,
                echo,
                requires_confirmation=True,
                describe_action=lambda args: f"Заблокировать {args.url}",
            ),
        ]
    )


def test_openai_schema_describes_arguments_without_titles() -> None:
    schema = make_registry().openai_tools()[0]

    assert schema["type"] == "function"
    function = schema["function"]
    assert function["name"] == "echo"
    assert function["parameters"]["required"] == ["url"]
    assert "title" not in function["parameters"]
    assert "title" not in function["parameters"]["properties"]["url"]
    assert function["parameters"]["properties"]["url"]["description"] == "Что вернуть."


def test_duplicate_tool_name_is_rejected() -> None:
    tool = Tool("echo", "Вернуть URL.", EchoArgs, echo)

    with pytest.raises(ValueError, match="дважды"):
        ToolRegistry([tool, tool])


def test_parse_arguments_validates_model_input() -> None:
    registry = make_registry()

    args = registry.parse_arguments("echo", '{"url": "http://a.test", "times": 2}')

    assert args == EchoArgs(url="http://a.test", times=2)


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [
        ("nope", "{}", "Инструмента nope нет"),
        ("echo", "{not json", "не JSON"),
        ("echo", "[1, 2]", "JSON-объектом"),
        ("echo", '{"times": 2}', "url"),
        ("echo", '{"url": "x", "times": 9}', "times"),
    ],
)
def test_parse_arguments_reports_problem_to_model(name: str, raw: str, expected: str) -> None:
    with pytest.raises(ToolError, match=expected):
        make_registry().parse_arguments(name, raw)


def test_parse_arguments_accepts_empty_string_as_no_arguments() -> None:
    class NoArgs(BaseModel):
        pass

    async def noop(args: NoArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(content={})

    registry = ToolRegistry([Tool("noop", "Ничего.", NoArgs, noop)])

    assert registry.parse_arguments("noop", "") == NoArgs()


async def test_call_returns_result_and_stores_artifacts() -> None:
    ctx = ToolContext(session_id="s1")

    result = await make_registry().call("echo", EchoArgs(url="u"), ctx)

    assert result.ok
    assert result.content == {"echo": ["u"]}
    assert ctx.artifacts == {"shot": b"png"}


async def test_tool_error_becomes_failed_result() -> None:
    result = await make_registry().call("refuse", EchoArgs(url="u"), ToolContext("s1"))

    assert not result.ok
    assert result.content == {"error": "хост в частной сети"}


async def test_unexpected_crash_does_not_leak_details_to_model() -> None:
    result = await make_registry().call("crash", EchoArgs(url="u"), ToolContext("s1"))

    assert not result.ok
    assert result.content == {"error": INTERNAL_ERROR}
    assert "secret" not in str(result.content)


async def test_unknown_tool_call_is_failed_result() -> None:
    result = await make_registry().call("nope", EchoArgs(url="u"), ToolContext("s1"))

    assert not result.ok


def test_action_summary_uses_describe_action() -> None:
    registry = make_registry()
    block = registry.get("block")
    echo_tool = registry.get("echo")
    assert block is not None
    assert echo_tool is not None

    assert block.requires_confirmation
    assert block.action_summary(EchoArgs(url="evil.test")) == "Заблокировать evil.test"
    assert echo_tool.action_summary(EchoArgs(url="a")).startswith("echo(")
