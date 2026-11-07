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


def test_a_429_keeps_its_diagnostics_and_loses_every_identifier() -> None:
    info = sanitize_provider_error(GROQ_429, max_retries=3)
    assert info == {
        "category": "rate_limited",
        "http_status": 429,
        "attempts": 4,  # the provider retries a 429 three times before raising
        "retries": 3,
        "persistent_429": True,
        "rate_limit": {
            "limit": "tokens_per_day",
            "limit_value": 200000,
            "used": 199500,
            "requested": 4500,
            "retry_in_s": 123.5,
        },
    }
    text = describe_error(info)
    assert text == (
        "HTTP 429 rate limited (tokens per day: limit 200000, used 199500, requested 4500; "
        "retry in 123.5 s), 4 attempt(s)"
    )
    kept = json.dumps(info) + text
    assert not any(s in kept for s in SENSITIVE)
    assert "organization" not in kept and "on_demand" not in kept  # no message text at all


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
    info = sanitize_provider_error(message, max_retries=3)
    assert (info["category"], info["http_status"], info["attempts"]) == (category, status, attempts)
    assert info["retries"] == attempts - 1 and info["persistent_429"] is (status == 429)
    text = describe_error(info)
    assert text.startswith(summary) and text.endswith(f"{attempts} attempt(s)")
    assert not any(s in json.dumps(info) + text for s in SENSITIVE)
    if category == "network_error":
        assert info["exception"] == "ConnectTimeout" and "(ConnectTimeout)" in text
    if status == 429:  # no details given: none invented
        assert info["rate_limit"] == dict.fromkeys(
            ("limit", "limit_value", "used", "requested", "retry_in_s")
        )
        assert "(limit type not stated)" in text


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
    llm = PacedLLM(ScriptedLLM(LLMError(GROQ_429)), pacer, max_retries=3)
    llm.start_record()
    with pytest.raises(LLMError) as raised:
        llm.complete_json(MESSAGES, {}, "rag_answer")
    assert str(raised.value) == describe_error(sanitize_provider_error(GROQ_429, max_retries=3))
    assert raised.value.__cause__ is None and raised.value.__suppress_context__  # no raw context
    assert llm.rate_limited["persistent_429"] and llm.rate_limited["rate_limit"]["used"] == 199500
    (call,) = llm.usage()["calls"]
    assert call["error"]["category"] == "rate_limited" and call["requests"] == 4
    assert not any(s in json.dumps(llm.usage()) + str(raised.value) for s in SENSITIVE)

    other = PacedLLM(ScriptedLLM(LLMError("Groq HTTP 400: bad")), pacer, max_retries=3)
    other.start_record()
    with pytest.raises(LLMError):
        other.complete_json(MESSAGES, {}, "rag_answer")
    (call,) = other.usage()["calls"]
    assert other.rate_limited is None and call["error"]["category"] == "request_error"
    assert call["requests"] == 1  # a 400 is not retried by the provider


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
