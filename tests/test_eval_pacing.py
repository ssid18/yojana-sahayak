"""Pacer and PacedLLM: header parsing, waits, fallback window, budget stops, usage, and
provider-error sanitising.

A fake clock stands in for time, so no test sleeps; scripted providers stand in for Groq,
so no test makes a network call. Identifiers and keys below are fictional.
"""

import json

import pytest

from app.llm.provider import LLMError, LLMResponse
from eval.pacing import (
    Limits,
    PacedLLM,
    Pacer,
    StopRequested,
    describe_error,
    parse_count,
    parse_duration,
    sanitize_provider_error,
)

ORG, PROJECT = "org_01fictional9xyz", "proj_02fictional8abc"
OTHER_KEY = "gsk_FictionalOtherKey1234567890abcdefXYZ"
GROQ_429 = (  # shaped like Groq's message, as GroqProvider raises it
    "Groq HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization "
    f"`{ORG}` project `{PROJECT}` service tier `on_demand` on tokens per day (TPD): "
    f"Limit 200000, Used 199500, Requested 4500. Please try again in 2m3.5s. Key {OTHER_KEY}"
)
SENSITIVE = (ORG, PROJECT, OTHER_KEY)

# 3,000 characters -> an estimated 1,000 prompt tokens; plus 2,048 output = 3,048 needed
MESSAGES = [{"role": "system", "content": "x" * 2400}, {"role": "user", "content": "y" * 600}]
NEEDED = 1000 + 2048


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def pacer_with(clock: Clock, **limits) -> Pacer:  # noqa: ANN003
    return Pacer(Limits(**limits), clock=clock, sleep=clock.sleep)


def headers(**kw: str) -> dict[str, str]:
    return {
        "status": "200",
        "limit_requests": "1000",
        "limit_tokens": "8000",
        "remaining_requests": "900",
        "remaining_tokens": "8000",
        "reset_requests": "1h",
        "reset_tokens": "0s",
        "retry_after": "unavailable",
    } | kw


def response(*rate_limits: dict, prompt: int = 1000, completion: int = 200) -> LLMResponse:
    return LLMResponse(
        content="{}",
        model="fake-llm",
        latency_s=0.1,
        prompt_tokens=prompt,
        completion_tokens=completion,
        rate_limits=list(rate_limits),
    )


class ScriptedLLM:
    """Returns (or raises) preset outputs in order."""

    model = "fake-llm"

    def __init__(self, *outputs: LLMResponse | Exception) -> None:
        self.outputs = list(outputs)
        self.closed = False

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("1m26.4s", 86.4),
        ("23.79s", 23.79),
        ("120ms", 0.12),
        ("2m59.56s", 179.56),
        ("1h2m3s", 3723.0),
        ("7m", 420.0),
        ("2", 2.0),  # retry-after style plain seconds
        ("0.5", 0.5),
    ],
)
def test_parse_duration(text: str, seconds: float) -> None:
    assert parse_duration(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", [None, "", "  ", "unavailable", "soon", "1x", "-3s", "nan", "s"])
def test_parse_duration_rejects_missing_and_unknown_values(text: str | None) -> None:
    assert parse_duration(text) is None


def test_parse_count() -> None:
    assert (parse_count("4210"), parse_count(" 7 ")) == (4210, 7)
    assert parse_count("unavailable") is parse_count("-1") is parse_count(None) is None


# ---------------------------------------------------------------- provider errors


def observed(*statuses: str, retry_after: str = "unavailable") -> list[dict]:
    """Allow-listed header records, one per HTTP attempt, as GroqProvider keeps them."""
    return [{"status": s, "retry_after": retry_after} for s in statuses]


def test_a_daily_429_keeps_its_diagnostics_and_loses_every_identifier() -> None:
    info = sanitize_provider_error(
        GROQ_429, max_retries=3, attempts=1, observed=observed("429", retry_after="400")
    )
    assert info == {
        "category": "rate_limited",
        "http_status": 429,
        "attempts": 1,  # counted by the provider: a daily limit is not retried
        "retries": 0,
        "http_statuses": ["429"],
        "daily_limit": True,
        "persistent_429": False,
        "rate_limit": {
            "limit": "tokens_per_day",
            "limit_value": 200000,
            "used": 199500,
            "requested": 4500,
            "retry_in_s": 123.5,
            "retry_after_s": 400.0,
        },
        "daily_limit_basis": "tokens_per_day",
    }
    text = describe_error(info)
    assert text == (
        "HTTP 429 rate limited (tokens per day: limit 200000, used 199500, requested 4500; "
        "retry in 123.5 s), 1 attempt(s)"
    )
    kept = json.dumps(info) + text
    assert not any(s in kept for s in SENSITIVE)
    assert "organization" not in kept and "on_demand" not in kept  # no message text at all


def test_a_per_minute_429_is_persistent_and_counted() -> None:
    message = (
        "Groq HTTP 429: limit on tokens per minute (TPM): Limit 8000, Used 7900, Requested 4100."
    )
    info = sanitize_provider_error(
        message, max_retries=3, attempts=4, observed=observed("429", "429", "429", "429")
    )
    assert (info["daily_limit"], info["persistent_429"], info["attempts"]) == (False, True, 4)
    assert info["http_statuses"] == ["429"] * 4 and info["daily_limit_basis"] is None
    long_wait = sanitize_provider_error(
        "Groq HTTP 429: slow down",
        max_retries=3,
        attempts=1,
        observed=observed("429", retry_after="300"),
    )
    assert long_wait["daily_limit_basis"] == "retry_after_over_120s"


@pytest.mark.parametrize(
    ("message", "category", "status", "attempts", "summary"),
    [
        (f"Groq HTTP 503: overloaded for {ORG}", "server_error", 503, 4, "HTTP 503 server error"),
        (
            f"Groq HTTP 400: bad field in {PROJECT}",
            "request_error",
            400,
            1,
            "HTTP 400 request error",
        ),
        (
            f"Groq HTTP 401: Invalid API Key {OTHER_KEY}",
            "auth_error",
            401,
            1,
            "HTTP 401 auth error",
        ),
        ("Groq request failed: ConnectTimeout", "network_error", None, 4, "network error"),
        (f"unexpected text about {ORG}", "provider_error", None, 1, "provider error"),
        ("Groq HTTP 429: Too many requests", "rate_limited", 429, 4, "HTTP 429 rate limited"),
    ],
)
def test_every_provider_error_becomes_allow_listed_fields(
    message: str, category: str, status: int | None, attempts: int, summary: str
) -> None:
    # Uncounted (a provider that does not report attempts): the policy's maximum, named so.
    info = sanitize_provider_error(message, max_retries=3)
    assert (info["category"], info["http_status"]) == (category, status)
    assert info["max_attempts_policy"] == attempts and "attempts" not in info
    assert info["persistent_429"] is (status == 429)
    text = describe_error(info)
    assert text.startswith(summary)
    assert text.endswith(f"up to {attempts} attempt(s) by retry policy")
    assert not any(s in json.dumps(info) + text for s in SENSITIVE)
    if category == "network_error":
        assert info["exception"] == "ConnectTimeout" and "(ConnectTimeout)" in text
    if status == 429:  # no details given: none invented
        assert info["rate_limit"] == dict.fromkeys(
            ("limit", "limit_value", "used", "requested", "retry_in_s", "retry_after_s")
        )
        assert "(limit type not stated)" in text
    # Counted: the provider's own numbers win.
    counted = sanitize_provider_error(
        message, max_retries=3, attempts=2, observed=observed("503", "503")
    )
    assert (counted["attempts"], counted["retries"]) == (2, 1)
    assert "max_attempts_policy" not in counted and describe_error(counted).endswith("2 attempt(s)")


def provider_response(status: int, message: str = "", retry_after: str | None = None):  # noqa: ANN201
    import httpx

    headers = {"retry-after": retry_after} if retry_after else {}
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers)


@pytest.mark.parametrize(
    ("status", "message", "retry_after", "allowed"),
    [
        (429, "Rate limit reached on tokens per day (TPD): Limit 200000", "2", False),
        (429, "Rate limit reached on requests per day (RPD)", None, False),
        (429, "Rate limit reached on tokens per minute (TPM)", "400", False),  # > 120 s
        (429, "Rate limit reached on tokens per minute (TPM)", "2", True),
        (429, "Rate limit reached on tokens per minute (TPM)", "120", True),  # not over 120
        (503, "busy", "400", True),  # only 429s are judged
    ],
)
def test_retry_hook_refuses_daily_and_long_429s(
    status: int, message: str, retry_after: str | None, allowed: bool
) -> None:
    from eval.pacing import retry_allowed

    assert retry_allowed(provider_response(status, message, retry_after)) is allowed


def test_retry_hook_survives_a_body_that_is_not_json() -> None:
    import httpx

    from eval.pacing import retry_allowed

    assert retry_allowed(httpx.Response(429, text="<html>", headers={"retry-after": "5"}))
    assert not retry_allowed(httpx.Response(429, text="<html>", headers={"retry-after": "500"}))


def test_a_missing_key_is_described_by_the_providers_fixed_message() -> None:
    info = sanitize_provider_error("GROQ_API_KEY is not set", max_retries=3)
    assert info["category"] == "missing_api_key"
    assert describe_error(info) == "GROQ_API_KEY is not set"


def test_prompt_estimate_is_characters_over_three_rounded_up() -> None:
    assert Pacer.estimate_prompt_tokens(MESSAGES) == 1000
    assert Pacer.estimate_prompt_tokens([{"content": "abcd"}, {"content": None}]) == 2


# ---------------------------------------------------------------- token waits


def test_no_wait_when_the_headers_show_enough_tokens() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    pacer.after_call(response(headers(remaining_tokens="5000", reset_tokens="30s")), NEEDED)
    plan = pacer.before_call(MESSAGES)
    assert plan == {
        "estimated_prompt_tokens": 1000,
        "needed_tokens": NEEDED,
        "wait_s": 0.0,
        "basis": "headers",
    }
    assert clock.sleeps == [] and pacer.wait_s == 0


def test_waits_out_the_rest_of_the_token_reset_plus_one_second() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    pacer.after_call(response(headers(remaining_tokens="2000", reset_tokens="30s")), NEEDED)
    clock.now += 10  # 20 s of the reset left
    plan = pacer.before_call(MESSAGES)
    assert plan["wait_s"] == 21.0 and plan["basis"] == "headers"
    assert sum(clock.sleeps) == pytest.approx(21.0) and max(clock.sleeps) <= 1.0  # short steps
    assert pacer.wait_s == pytest.approx(21.0)


def test_no_wait_once_the_token_reset_has_passed() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    pacer.after_call(response(headers(remaining_tokens="0", reset_tokens="5s")), NEEDED)
    clock.now += 6
    assert pacer.before_call(MESSAGES)["wait_s"] == 0.0


def test_without_headers_the_own_60_second_window_is_kept_under_tpm() -> None:
    clock = Clock()
    pacer = pacer_with(clock, tpm=8000)
    pacer.after_call(response(prompt=3000, completion=500), NEEDED)  # 3,500 at t=1000
    clock.now += 10
    pacer.after_call(response(prompt=1500, completion=500), NEEDED)  # 2,000 at t=1010
    clock.now += 5  # t=1015: 5,500 used; 3,048 more would pass 8,000
    plan = pacer.before_call(MESSAGES)
    # until the first call leaves the window (t=1060), plus 1 s
    assert plan["basis"] == "window" and plan["wait_s"] == pytest.approx(46.0)
    assert pacer.wait_for(NEEDED) == (0.0, "window")  # it fits now


def test_unparseable_headers_fall_back_to_the_window() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    bad = headers(remaining_tokens="unavailable", reset_tokens="unavailable")
    pacer.after_call(response(bad, prompt=7000, completion=500), NEEDED)
    assert pacer.before_call(MESSAGES) == {
        "estimated_prompt_tokens": 1000,
        "needed_tokens": NEEDED,
        "wait_s": 61.0,
        "basis": "window",
    }


def test_a_call_larger_than_the_limit_waits_only_for_an_empty_window() -> None:
    clock = Clock()
    pacer = pacer_with(clock, tpm=3000)
    assert pacer.before_call(MESSAGES)["wait_s"] == 0.0  # empty window: go
    pacer.after_call(response(prompt=3000, completion=100), NEEDED)
    assert pacer.before_call(MESSAGES)["wait_s"] == 61.0


def test_a_requested_stop_interrupts_a_wait_before_the_call() -> None:
    clock = Clock()
    stop = {"now": False}

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        stop["now"] = len(clock.sleeps) == 3

    pacer = Pacer(Limits(), clock=clock, sleep=sleep, should_stop=lambda: stop["now"])
    pacer.after_call(response(headers(remaining_tokens="0", reset_tokens="30s")), NEEDED)
    with pytest.raises(StopRequested):
        pacer.before_call(MESSAGES)
    assert len(clock.sleeps) == 3  # stopped within one step of the request


# ---------------------------------------------------------------- request budget


def test_stops_before_a_record_when_the_daily_requests_run_low() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    pacer.after_call(response(headers(remaining_requests="2")), NEEDED)
    assert pacer.budget_stop() is None
    pacer.after_call(response(headers(remaining_requests="1", reset_requests="3h2m")), NEEDED)
    assert pacer.budget_stop() == "daily request limit: 1 remaining (resets in 3h2m)"
    clock.now += 120
    assert pacer.requests_reset_in() == pytest.approx(3 * 3600)


def test_max_requests_counts_every_http_attempt() -> None:
    pacer = pacer_with(Clock(), max_requests=5)
    pacer.after_call(response(headers(status="429"), headers(), headers()), NEEDED)
    assert pacer.requests == 3 and pacer.budget_stop() is None  # 3 + 2 <= 5
    pacer.after_call(response(headers()), NEEDED)
    assert pacer.budget_stop() == "--max-requests 5 would be exceeded (4 used)"


def test_a_record_that_needs_more_requests_stops_earlier() -> None:
    """The judge's records need 2 x (1 + cited sentences) requests, not 2."""
    pacer = pacer_with(Clock(), max_requests=10)
    pacer.after_call(response(headers(remaining_requests="6")), NEEDED)
    assert pacer.budget_stop() is None and pacer.budget_stop(need=6) is None
    assert pacer.budget_stop(need=7) == "daily request limit: 6 remaining (resets in 1h)"
    capped = pacer_with(Clock(), max_requests=5)
    capped.after_call(response(), NEEDED)
    assert capped.budget_stop(need=4) is None
    assert capped.budget_stop(need=5) == "--max-requests 5 would be exceeded (1 used)"


def test_rpd_applies_when_no_request_headers_are_seen() -> None:
    pacer = pacer_with(Clock(), rpd=3)
    pacer.after_call(response(), NEEDED)  # no headers: one request counted
    assert pacer.budget_stop() is None
    pacer.after_call(response(), NEEDED)
    assert pacer.budget_stop() == "--rpd 3 would be exceeded (2 used by this run)"
    assert pacer.requests_reset_in() is None


# ---------------------------------------------------------------- PacedLLM


def test_paced_llm_records_usage_per_record() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    inner = ScriptedLLM(
        response(headers(remaining_tokens="1000", reset_tokens="10s"), prompt=900),
        response(headers(), prompt=950),
    )
    llm = PacedLLM(inner, pacer, max_retries=3)
    assert llm.model == "fake-llm"
    llm.start_record()
    llm.complete_json(MESSAGES, {}, "rag_answer")
    llm.complete_json(MESSAGES, {}, "rag_answer")  # 1,000 left < 3,048: waits 10 s + 1 s
    usage = llm.usage()
    assert usage["requests"] == 2 and usage["wait_s"] == 11.0
    assert [c["wait_s"] for c in usage["calls"]] == [0.0, 11.0]
    assert [(c["estimated_prompt_tokens"], c["prompt_tokens"]) for c in usage["calls"]] == [
        (1000, 900),
        (1000, 950),
    ]
    llm.start_record()
    assert llm.usage() == {"calls": [], "requests": 0, "wait_s": 0}
    llm.close()
    assert inner.closed


def test_paced_llm_reraises_only_the_sanitized_summary() -> None:
    pacer = pacer_with(Clock())
    daily = LLMError(GROQ_429, attempts=1, observed=observed("429", retry_after="400"))
    llm = PacedLLM(ScriptedLLM(daily), pacer, max_retries=3)
    llm.start_record()
    with pytest.raises(LLMError) as raised:
        llm.complete_json(MESSAGES, {}, "rag_answer")
    expected = sanitize_provider_error(
        GROQ_429, max_retries=3, attempts=1, observed=observed("429", retry_after="400")
    )
    assert str(raised.value) == describe_error(expected)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__  # no raw context
    assert llm.daily_limited == expected and llm.rate_limited is None
    (call,) = llm.usage()["calls"]
    assert (call["attempts"], call["requests"], call["http_statuses"]) == (1, 1, ["429"])
    assert not any(s in json.dumps(llm.usage()) + str(raised.value) for s in SENSITIVE)

    per_minute = LLMError("Groq HTTP 429: (TPM)", attempts=4, observed=observed(*["429"] * 4))
    limited = PacedLLM(ScriptedLLM(per_minute), pacer, max_retries=3)
    limited.start_record()
    with pytest.raises(LLMError):
        limited.complete_json(MESSAGES, {}, "rag_answer")
    assert limited.rate_limited["persistent_429"] and limited.daily_limited is None
    assert limited.totals["http_429"] == 4 and limited.totals["transport_retries"] == 3

    other = PacedLLM(ScriptedLLM(LLMError("Groq HTTP 400: bad")), pacer, max_retries=3)
    other.start_record()
    with pytest.raises(LLMError):
        other.complete_json(MESSAGES, {}, "rag_answer")
    (call,) = other.usage()["calls"]
    assert other.rate_limited is None and call["error"]["category"] == "request_error"
    assert call["requests"] == 1 and call["attempts"] is None  # uncounted: policy maximum, 1


def test_paced_llm_counts_the_providers_retries_on_success() -> None:
    pacer = pacer_with(Clock())
    retried = response(headers(status="429"), headers(), prompt=900, completion=150)
    retried.transport_retries = 1
    llm = PacedLLM(ScriptedLLM(retried), pacer, max_retries=3)
    llm.start_record()
    llm.complete_json(MESSAGES, {}, "rag_answer")
    (call,) = llm.usage()["calls"]
    assert (call["attempts"], call["transport_retries"], call["requests"]) == (2, 1, 2)
    assert call["http_statuses"] == ["429", "200"] and call["completion_tokens"] == 150
    assert llm.totals == {
        "calls": 1,
        "requests": 2,
        "prompt_tokens": 900,
        "completion_tokens": 150,
        "http_429": 1,
        "transport_retries": 1,
    }


def test_captured_model_output_is_kept_aside_and_changes_nothing_returned() -> None:
    from eval.pacing import model_output

    content = json.dumps(
        {
            "sentences": [
                {"text": "Aadhaar seeding is required.", "is_factual": False, "citations": []}
            ],
            "abstain": False,
            "abstain_reason": None,
        }
    )
    reply = LLMResponse(content=content, model="fake-llm", latency_s=0.1)
    plain = PacedLLM(ScriptedLLM(reply), pacer_with(Clock()), max_retries=3)
    capturing = PacedLLM(
        ScriptedLLM(reply), pacer_with(Clock()), max_retries=3, capture_outputs=True
    )
    for llm in (plain, capturing):
        llm.start_record()
        assert llm.complete_json(MESSAGES, {}, "rag_answer") == reply  # returned unchanged
        assert "discarded_model_output" not in json.dumps(llm.usage())
    assert plain.outputs() == [None]
    assert capturing.outputs() == [model_output(content)]
    assert capturing.outputs()[0]["sentences"][0]["is_factual"] is False
    assert model_output("not json") == {"parsed": False}  # no raw text kept


def test_after_a_provider_error_the_own_window_governs() -> None:
    clock = Clock()
    pacer = pacer_with(clock)
    pacer.after_call(response(headers(remaining_tokens="7000", reset_tokens="5s")), NEEDED)
    llm = PacedLLM(ScriptedLLM(LLMError("Groq HTTP 503: down")), pacer, max_retries=3)
    with pytest.raises(LLMError):
        llm.complete_json(MESSAGES, {}, "rag_answer")
    # headers are dropped; the failed call counts at its full budget: 1,200 + 3,048 used
    assert pacer.wait_for(NEEDED) == (0.0, "window")
    assert pacer.wait_for(5000)[1] == "window" and pacer.wait_for(5000)[0] > 0


def test_the_error_code_is_kept_and_the_error_text_dropped() -> None:
    import httpx

    from app.config import Settings
    from app.llm.provider import GroqProvider

    body = {
        "error": {
            "message": f"Failed to validate JSON for {ORG}. SECRET_MESSAGE_TEXT",
            "type": "invalid_request_error",
            "code": "json_validate_failed",
            "failed_generation": '{"SECRET_FAILED_GENERATION": true}',
        }
    }
    settings = Settings(_env_file=None, groq_api_key="gsk_fake_test_key_0123456789")
    inner = GroqProvider(
        settings, transport=httpx.MockTransport(lambda r: httpx.Response(400, json=body))
    )
    plain = PacedLLM(inner, pacer_with(Clock()), max_retries=3)  # the answer runner's default
    plain.start_record()
    with pytest.raises(LLMError) as raised:
        plain.complete_json(MESSAGES, {}, "rag_answer")
    assert raised.value.code is None and "error_code" not in plain.usage()["calls"][0]["error"]
    llm = PacedLLM(inner, pacer_with(Clock()), max_retries=3, keep_error_code=True)
    llm.start_record()
    with pytest.raises(LLMError) as raised:
        llm.complete_json(MESSAGES, {}, "judge_behaviour")
    assert raised.value.code == "json_validate_failed"
    (call,) = llm.usage()["calls"]
    info = call["error"]
    assert info["error_code"] == "json_validate_failed" and info["http_status"] == 400
    assert info["category"] == "request_error"
    stored = json.dumps(llm.usage()) + str(raised.value)
    for secret in ("SECRET_MESSAGE_TEXT", "SECRET_FAILED_GENERATION", "Failed to validate", ORG):
        assert secret not in stored
    assert describe_error(info) == "HTTP 400 request error [json_validate_failed], 1 attempt(s)"


@pytest.mark.parametrize("code", ["Not-Allowed", "x" * 41, "json validate"])
def test_a_code_outside_the_allow_list_is_dropped(code: str) -> None:
    info = sanitize_provider_error("Groq HTTP 400: text", max_retries=3, attempts=1, code=code)
    assert "error_code" not in info
    assert "error_code" not in sanitize_provider_error("Groq HTTP 400: text", max_retries=3)
