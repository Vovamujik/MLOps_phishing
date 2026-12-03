"""Сборка реестра: все десять инструментов, схемы, подтверждения."""

import httpx
import pytest

from mlops_phishing.agent.toolbox import ToolDeps, build_registry
from mlops_phishing.agent.tools.base import ToolError
from mlops_phishing.config import Settings

from .agent_fakes import MemoryStore, StubAnalyst, StubScreenshotter, make_guard

NAMES = [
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
]


@pytest.fixture
def registry():
    deps = ToolDeps(
        settings=Settings(),
        http=httpx.AsyncClient(),
        store=MemoryStore(),
        page_analyst=StubAnalyst(),
        screenshotter=StubScreenshotter(),
        guard=make_guard(),
    )
    return build_registry(deps)


def test_all_ten_tools_are_registered(registry):
    assert sorted(registry.names) == sorted(NAMES)


def test_exactly_two_tools_require_confirmation(registry):
    confirming = [name for name in registry.names if registry.get(name).requires_confirmation]

    assert sorted(confirming) == ["add_to_blocklist", "remove_from_blocklist"]


def test_schemas_are_valid_and_every_argument_is_described(registry):
    for schema in registry.openai_tools():
        function = schema["function"]
        assert function["description"], function["name"]
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        for name, prop in parameters["properties"].items():
            assert prop.get("description"), f"{function['name']}.{name} без описания"


def test_arguments_from_the_model_are_validated(registry):
    args = registry.parse_arguments(
        "save_report",
        '{"url": "http://a.test", "verdict": "phishing", "confidence": 0.5,'
        ' "summary": "Достаточно длинный текст"}',
    )
    assert args.verdict.value == "phishing"
    with pytest.raises(ToolError, match="Неверные аргументы"):
        registry.parse_arguments("save_report", '{"url": "http://a.test"}')
