"""The LLM router: one strict-JSON call, the message passed as delimited data, three labels."""

import json

import pytest

from app.agent.router import (
    MAX_MESSAGE_CHARS,
    PROMPT_DIR,
    ROUTE_SCHEMA,
    LLMRouter,
    Route,
    RouterError,
    router_settings,
)
from app.llm.provider import LLMError
from tests.rag_fakes import FakeLLM


def router(*outputs) -> tuple[LLMRouter, FakeLLM]:  # noqa: ANN002
    llm = FakeLLM(*outputs)
    return LLMRouter(llm, "router_v1"), llm


@pytest.mark.parametrize("label", [r.value for r in Route])
def test_labels(label: str) -> None:
    r, _ = router(json.dumps({"route": label}))
    assert r.route("a message") is Route(label)


def test_the_call() -> None:
    r, llm = router('{"route": "info"}')
    route, response = r.classify("What does PM-KISAN give?")
    assert route is Route.INFO and response.prompt_tokens == 100
    system, user = llm.calls[0]
    assert system == {
        "role": "system",
        "content": (PROMPT_DIR / "router_v1.md").read_text(encoding="utf-8"),
    }
    assert user == {"role": "user", "content": "Message:\n<<<\nWhat does PM-KISAN give?\n>>>"}


def test_long_messages_are_cut() -> None:
    r, llm = router('{"route": "info"}')
    r.route("x" * (MAX_MESSAGE_CHARS + 500))
    assert llm.calls[0][1]["content"].count("x") == MAX_MESSAGE_CHARS


def test_schema_allows_only_the_three_labels() -> None:
    assert ROUTE_SCHEMA["properties"]["route"]["enum"] == ["info", "eligibility", "out_of_scope"]
    assert ROUTE_SCHEMA["additionalProperties"] is False and ROUTE_SCHEMA["required"] == ["route"]


@pytest.mark.parametrize(
    "output",
    ['{"route": "eligible"}', '{"label": "info"}', '["info"]', "info", '{"route": null}', ""],
)
def test_unusable_output(output: str) -> None:
    r, _ = router(output)
    with pytest.raises(RouterError, match="unusable"):
        r.route("a message")


def test_provider_error() -> None:
    r, _ = router(LLMError("HTTP 503"))
    with pytest.raises(RouterError, match="provider error"):
        r.route("a message")


def test_router_settings(settings) -> None:  # noqa: ANN001
    s = router_settings(settings)
    assert s.llm_reasoning_effort == "low" and s.llm_max_completion_tokens == 1024
    assert s.groq_model == settings.groq_model
    assert settings.llm_reasoning_effort == "medium"  # the answer pipeline keeps its own


def test_the_prompt_names_the_three_schemes_and_the_labels() -> None:
    text = (PROMPT_DIR / "router_v1.md").read_text(encoding="utf-8")
    for word in ("PM-KISAN", "PMAY-U 2.0", "PMAY-G", '"eligibility"', '"info"', '"out_of_scope"'):
        assert word in text
