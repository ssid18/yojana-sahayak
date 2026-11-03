"""Groq provider over a mocked HTTP transport (no network): request shape, retries,
and the API key never appearing in errors."""

import json

import httpx
import pytest

from app.config import Settings
from app.llm.provider import GroqProvider, LLMError
from app.models import RAG_ANSWER_SCHEMA

FAKE_KEY = "gsk_fake_test_key_0123456789"
OK_BODY = {
    "model": "openai/gpt-oss-120b",
    "choices": [{"message": {"content": '{"x": 1}'}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 50,
        "completion_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 4},
    },
}


def provider(handler, **kw) -> tuple[GroqProvider, list[float]]:  # noqa: ANN001
    settings = Settings(_env_file=None, groq_api_key=FAKE_KEY, **kw)
    slept: list[float] = []
    return GroqProvider(settings, transport=httpx.MockTransport(handler), sleep=slept.append), slept


def call(p: GroqProvider):  # noqa: ANN201
    return p.complete_json([{"role": "user", "content": "q"}], RAG_ANSWER_SCHEMA, "rag_answer")


def test_request_uses_strict_json_schema_and_reasoning_settings() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=OK_BODY)

    p, _ = provider(handler)
    resp = call(p)
    body = json.loads(seen[0].content)
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == RAG_ANSWER_SCHEMA
    assert body["reasoning_effort"] == "medium" and body["include_reasoning"] is False
    assert body["temperature"] == 0.0 and "stream" not in body
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert (resp.content, resp.prompt_tokens, resp.reasoning_tokens) == ('{"x": 1}', 50, 4)


def test_429_is_retried_honouring_retry_after() -> None:
    responses = [
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(200, json=OK_BODY),
    ]
    p, slept = provider(lambda request: responses.pop(0))
    resp = call(p)
    assert slept == [2.0] and resp.transport_retries == 1


def test_persistent_5xx_raises_after_max_retries() -> None:
    p, slept = provider(
        lambda r: httpx.Response(503, json={"error": {"message": "busy"}}), llm_max_retries=2
    )
    with pytest.raises(LLMError, match="Groq HTTP 503: busy"):
        call(p)
    assert len(slept) == 2


def test_api_key_never_appears_in_errors() -> None:
    echo = {"error": {"message": f"Invalid API Key {FAKE_KEY}"}}
    p, _ = provider(lambda r: httpx.Response(401, json=echo))
    with pytest.raises(LLMError) as exc:
        call(p)
    assert FAKE_KEY not in str(exc.value) and "***" in str(exc.value)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect {FAKE_KEY}")

    p, _ = provider(boom, llm_max_retries=1)
    with pytest.raises(LLMError) as exc:
        call(p)
    assert FAKE_KEY not in str(exc.value) and "ConnectError" in str(exc.value)


def test_missing_key_is_a_clear_error() -> None:
    with pytest.raises(LLMError, match="GROQ_API_KEY is not set"):
        GroqProvider(Settings(_env_file=None, groq_api_key=None))
