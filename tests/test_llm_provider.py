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


def test_errors_carry_the_attempts_actually_made() -> None:
    p, slept = provider(lambda r: httpx.Response(429, headers={"retry-after": "1"}))
    with pytest.raises(LLMError) as exc:
        call(p)
    assert exc.value.attempts == 4 and len(slept) == 3  # 1 + 3 retries
    assert [o["status"] for o in exc.value.observed] == ["429"] * 4

    p, slept = provider(lambda r: httpx.Response(400, json={"error": {"message": "bad"}}))
    with pytest.raises(LLMError) as exc:
        call(p)
    assert exc.value.attempts == 1 and slept == []  # a 400 is not retried

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    p, _ = provider(boom, llm_max_retries=2)
    with pytest.raises(LLMError) as exc:
        call(p)
    assert exc.value.attempts == 3
    assert [o["status"] for o in exc.value.observed] == ["no_response"] * 3


def test_a_429_that_succeeds_later_reports_its_real_retries() -> None:
    responses = [
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(200, json=OK_BODY),
    ]
    p, slept = provider(lambda r: responses.pop(0))
    resp = call(p)
    assert resp.transport_retries == 1 and slept == [2.0]
    assert [rl["status"] for rl in resp.rate_limits] == ["429", "200"]


def test_should_retry_hook_stops_retrying_without_sleeping() -> None:
    settings = Settings(_env_file=None, groq_api_key=FAKE_KEY)
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        return httpx.Response(429, headers={"retry-after": "600"})

    slept: list[float] = []
    p = GroqProvider(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=slept.append,
        should_retry=lambda response: response.status_code != 429,
    )
    with pytest.raises(LLMError, match="Groq HTTP 429") as exc:
        call(p)
    assert len(seen) == 1 and slept == [] and exc.value.attempts == 1


def test_without_a_hook_retries_are_unchanged() -> None:
    p, slept = provider(lambda r: httpx.Response(429, headers={"retry-after": "600"}))
    with pytest.raises(LLMError):
        call(p)
    assert slept == [60.0, 60.0, 60.0]  # retry-after capped at 60 s, as before


def test_missing_key_is_a_clear_error() -> None:
    with pytest.raises(LLMError, match="GROQ_API_KEY is not set"):
        GroqProvider(Settings(_env_file=None, groq_api_key=None))


# ---------------------------------------------------------------- rate-limit headers

RATE_HEADERS = {
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "993",
    "x-ratelimit-remaining-tokens": "4210",
    "x-ratelimit-reset-requests": "10m4.32s",
    "x-ratelimit-reset-tokens": "28.4s",
    "x-request-id": "req_unrelated_123",
    "set-cookie": "session=should_never_be_logged",
}


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def info(self, event: str, **kw) -> None:
        self.events.append((event, kw))


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    import app.llm.provider as provider_module

    rec = Recorder()
    monkeypatch.setattr(provider_module, "log", rec)
    return rec


def test_rate_limit_headers_are_logged_and_returned(recorder: Recorder) -> None:
    p, _ = provider(lambda r: httpx.Response(200, json=OK_BODY, headers=RATE_HEADERS))
    resp = call(p)
    (info,) = resp.rate_limits
    assert info == {
        "status": "200",
        "limit_requests": "1000",
        "limit_tokens": "8000",
        "remaining_requests": "993",
        "remaining_tokens": "4210",
        "reset_requests": "10m4.32s",
        "reset_tokens": "28.4s",
        "retry_after": "unavailable",  # only sent with 429
    }
    ((event, logged),) = recorder.events
    assert event == "groq_rate_limit" and logged["remaining_tokens"] == "4210"
    text = repr(recorder.events)
    for secret in (FAKE_KEY, "Bearer", "authorization", "session=", "req_unrelated", '"q"'):
        assert secret not in text  # no credentials, auth header, unrelated headers or body


def test_missing_rate_limit_headers_are_unavailable(recorder: Recorder) -> None:
    p, _ = provider(lambda r: httpx.Response(200, json=OK_BODY))
    (info,) = call(p).rate_limits
    assert set(info.values()) == {"200", "unavailable"}
    assert len(recorder.events) == 1


def test_every_attempt_is_observed_including_429_and_network_errors(recorder: Recorder) -> None:
    responses = [
        httpx.Response(429, headers={**RATE_HEADERS, "retry-after": "3"}),
        httpx.Response(200, json=OK_BODY, headers=RATE_HEADERS),
    ]
    p, _ = provider(lambda r: responses.pop(0))
    first, second = call(p).rate_limits
    assert (first["status"], first["retry_after"]) == ("429", "3")
    assert second["status"] == "200" and len(recorder.events) == 2

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    p, _ = provider(boom, llm_max_retries=0)
    with pytest.raises(LLMError):
        call(p)
    assert recorder.events[-1][1]["status"] == "no_response"
    assert recorder.events[-1][1]["remaining_tokens"] == "unavailable"


SCHEMA_REJECTION = {
    "error": {
        "message": "Failed to validate JSON. SECRET_MESSAGE_TEXT",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": '{"SECRET_FAILED_GENERATION": true}',
    }
}


@pytest.mark.parametrize(
    ("code", "kept"),
    [
        ("json_validate_failed", "json_validate_failed"),
        ("model_terminated", "model_terminated"),
        ("Bad-Code", None),  # not lowercase letters and underscores
        ("a" * 41, None),  # over 40 characters
        (12, None),
        (None, None),
    ],
)
def test_only_an_allow_listed_error_code_is_kept_on_the_error(
    code: object, kept: str | None
) -> None:
    body = json.loads(json.dumps(SCHEMA_REJECTION))
    body["error"]["code"] = code
    p, _ = provider(lambda r: httpx.Response(400, json=body))
    with pytest.raises(LLMError) as exc:
        call(p)
    assert exc.value.code == kept
    assert "SECRET_FAILED_GENERATION" not in str(exc.value)  # failed_generation is never read
