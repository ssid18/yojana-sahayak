"""Request pacing for full-mode eval runs. No live call is made here: this module only
decides when the wrapped provider may be called.

Limits assumed are the documented ones for the configured Groq model: 8,000 tokens per
minute (--tpm) and 1,000 requests per day (--rpd). Nothing else is assumed (no daily
token cap is paced against); a daily-limit 429, or a 429 that survives the provider's own
retries, stops the run instead.

Before each LLM call (`PacedLLM.complete_json`):
- tokens needed = a prompt estimate (characters / 3, logged next to the real prompt
  count) + the output limit (`llm_max_completion_tokens`);
- if the last response's `x-ratelimit-remaining-tokens` is below that, wait out the rest
  of its `x-ratelimit-reset-tokens` plus 1 s;
- if those headers are missing or unparseable, keep this run's own token use over the
  last 60 s under --tpm instead.
Before each record (`Pacer.budget_stop`): stop cleanly when `x-ratelimit-remaining-requests`
is below 2 (the most one record uses: the answer and its one retry), when --max-requests
would be exceeded, or, with no request headers, when this run's own count would pass
--rpd. Every HTTP attempt counts as a request, including 429s and transport retries.

Daily limits: Groq sends no daily-token header, so a tokens-per-day limit shows up only as
a 429. `retry_allowed` (given to GroqProvider as its `should_retry` hook) refuses to retry
a 429 for a per-day limit (TPD / RPD) or with retry-after over 120 s: the provider raises
at once, without sleeping, and the run stops cleanly. Per-minute 429s keep the provider's
normal retries.

Provider errors: the text a provider error carries (Groq's error body) is never kept.
`sanitize_provider_error` reads only allow-listed facts from it: HTTP status, an error
category, the provider's short error code (`error_code`: lowercase letters and
underscores, at most 40 characters, e.g. "json_validate_failed"; never the message or a
failed generation), which rate limit was hit with its numbers and retry delay, whether it
is a daily limit, and the attempts the provider counted (or, when a provider does not
count them, the retry policy's maximum, named `max_attempts_policy`). `PacedLLM`
re-raises with that summary alone. The error code is kept only when the caller asks for
it (`keep_error_code`, used by the judge runner); otherwise it is not recorded, as before.

`PacedLLM` also records, per call, the HTTP attempts, statuses and transport retries the
provider actually made, and (`capture_outputs`) the model's parsed output for the
runner's developer-only diagnostics; neither changes what the wrapped call returns.

The clock and sleep are injectable, so tests never wait.
"""

import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from pydantic import ValidationError

from app.llm.provider import RETRY_STATUS, LLMError, LLMResponse, safe_error_code
from app.models import RAGAnswer

CHARS_PER_TOKEN = 3  # prompt estimate; the real count is logged next to it
LONG_RETRY_AFTER_S = 120.0  # a 429 asking to wait longer than this is not retried
WINDOW_S = 60.0  # fallback token window
SAFETY_S = 1.0  # added to every wait
WAIT_STEP_S = 1.0  # waits sleep in steps so a requested stop is honoured
REQUESTS_PER_RECORD = 2  # the answer and its one retry
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_DURATION = re.compile(
    r"(?:(?P<h>[0-9]+(?:\.[0-9]+)?)h)?"
    r"(?:(?P<m>[0-9]+(?:\.[0-9]+)?)m(?!s))?"
    r"(?:(?P<s>[0-9]+(?:\.[0-9]+)?)s)?"
    r"(?:(?P<ms>[0-9]+(?:\.[0-9]+)?)ms)?"
)
_HTTP_STATUS = re.compile(r"\bHTTP ([1-5][0-9]{2})\b")
_NETWORK = re.compile(r"\brequest failed: ([A-Za-z][A-Za-z0-9_]{0,40})\s*$")
_LIMIT_KIND = re.compile(r"\((RPM|RPD|TPM|TPD)\)")
_LIMIT_PHRASE = re.compile(r"\b(requests|tokens) per (minute|day)\b", re.IGNORECASE)
DAILY_LIMITS = ("tokens_per_day", "requests_per_day")
_LIMIT_NUMBERS = re.compile(r"\bLimit ([0-9]+), Used ([0-9]+), Requested ([0-9]+)")
_RETRY_IN = re.compile(r"\btry again in ((?:[0-9]+(?:\.[0-9]+)?(?:ms|h|m|s))+)")
LIMIT_KINDS = {
    "RPM": "requests_per_minute",
    "RPD": "requests_per_day",
    "TPM": "tokens_per_minute",
    "TPD": "tokens_per_day",
}
MISSING_KEY = "GROQ_API_KEY is not set"  # the provider's own fixed message


class StopRequested(RuntimeError):
    """A stop (Ctrl-C) was requested while waiting; the call was not made."""


def parse_duration(text: str | None) -> float | None:
    """Seconds from a Groq duration ("1m26.4s", "23.79s", "120ms") or plain seconds
    ("2", as in retry-after). None if missing ("unavailable") or unparseable."""
    if text is None or not text.strip():
        return None
    text = text.strip()
    if _NUMBER.fullmatch(text):
        return float(text)
    m = _DURATION.fullmatch(text)
    if m is None or not any(m.groupdict().values()):
        return None
    hours, minutes, seconds, millis = (float(m[g] or 0) for g in ("h", "m", "s", "ms"))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def parse_count(text: str | None) -> int | None:
    """A non-negative integer header value; None if missing or unparseable."""
    if text is None or not text.strip().isdigit():
        return None
    return int(text.strip())


def _category(status: int | None) -> str:
    if status is None:
        return "provider_error"
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth_error"
    if status >= 500:
        return "server_error"
    if status >= 400:
        return "request_error"
    return "http_error"


def limit_kind(text: str) -> str | None:
    """Which rate limit a 429 message names ("tokens_per_day", ...), if any."""
    tagged = _LIMIT_KIND.search(text)
    if tagged:
        return LIMIT_KINDS[tagged.group(1)]
    phrase = _LIMIT_PHRASE.search(text)
    return f"{phrase.group(1).lower()}_per_{phrase.group(2).lower()}" if phrase else None


def daily_limit_basis(kind: str | None, retry_after_s: float | None) -> str | None:
    """Why a 429 must not be retried (None: retry as usual)."""
    if kind in DAILY_LIMITS:
        return kind
    if retry_after_s is not None and retry_after_s > LONG_RETRY_AFTER_S:
        return "retry_after_over_120s"
    return None


def retry_allowed(response: httpx.Response) -> bool:
    """GroqProvider `should_retry` hook: no retry (and no sleep) for a per-day 429 or a
    429 asking to wait over 120 s. The body is read only to classify it; nothing is kept."""
    if response.status_code != 429:
        return True
    try:
        message = str((response.json().get("error") or {}).get("message") or "")
    except (ValueError, AttributeError):
        message = ""
    retry_after = parse_duration(response.headers.get("retry-after"))
    return daily_limit_basis(limit_kind(message), retry_after) is None


def sanitize_provider_error(
    text: str,
    *,
    max_retries: int,
    attempts: int | None = None,
    observed: list[dict] | None = None,
    code: str | None = None,
) -> dict:
    """Allow-listed facts from a provider error; nothing else is kept.

    `code`: the provider's short error code (allow-listed again here; anything else is
    dropped).

    `attempts` / `observed` are what the provider counted and saw (HTTP status and the
    allow-listed rate-limit headers per attempt). Without them the attempts are not
    known: `max_attempts_policy` then gives the retry policy's maximum (a 429, 5xx or
    network failure is raised only after `max_retries` retries; any other status at once)."""
    status_match = _HTTP_STATUS.search(text)
    status = int(status_match.group(1)) if status_match else None
    network = _NETWORK.search(text) if status is None else None
    if text.strip() == MISSING_KEY:
        category = "missing_api_key"
    elif network:
        category = "network_error"
    else:
        category = _category(status)
    observed = observed or []
    info: dict = {"category": category, "http_status": status}
    if safe_error_code(code):  # only when a code is kept: records without one are unchanged
        info["error_code"] = safe_error_code(code)
    if attempts is not None:
        info |= {"attempts": attempts, "retries": attempts - 1}
    else:
        retried = network is not None or status in RETRY_STATUS
        info["max_attempts_policy"] = max_retries + 1 if retried else 1
    info["http_statuses"] = [str(o.get("status", "unavailable")) for o in observed]
    info["daily_limit"] = False
    info["persistent_429"] = False
    if network:
        info["exception"] = network.group(1)
    if status == 429:
        numbers = _LIMIT_NUMBERS.search(text)
        retry = _RETRY_IN.search(text)
        retry_after = parse_duration(observed[-1].get("retry_after")) if observed else None
        kind = limit_kind(text)
        info["rate_limit"] = {
            "limit": kind,
            "limit_value": int(numbers.group(1)) if numbers else None,
            "used": int(numbers.group(2)) if numbers else None,
            "requested": int(numbers.group(3)) if numbers else None,
            "retry_in_s": parse_duration(retry.group(1)) if retry else None,
            "retry_after_s": retry_after,
        }
        basis = daily_limit_basis(kind, retry_after)
        info["daily_limit"] = basis is not None
        info["daily_limit_basis"] = basis
        info["persistent_429"] = basis is None  # retried until the provider gave up
    return info


def _attempts_text(info: dict) -> str:
    if "attempts" in info:
        return f"{info['attempts']} attempt(s)"
    return f"up to {info['max_attempts_policy']} attempt(s) by retry policy"


def describe_error(info: dict) -> str:
    """One line from sanitized fields only, e.g. "HTTP 429 rate limited (tokens per day:
    limit 200000, used 199500, requested 4500; retry in 123.5 s), 4 attempt(s)"."""
    if info["category"] == "missing_api_key":
        return MISSING_KEY
    head = " ".join(
        part
        for part in (
            f"HTTP {info['http_status']}" if info["http_status"] else None,
            info["category"].replace("_", " "),
            f"[{info['error_code']}]" if info.get("error_code") else None,
            f"({info['exception']})" if info.get("exception") else None,
        )
        if part
    )
    limit = info.get("rate_limit")
    if limit:
        facts = [
            f"{label} {limit[key]}"
            for label, key in (
                ("limit", "limit_value"),
                ("used", "used"),
                ("requested", "requested"),
            )
            if limit[key] is not None
        ]
        kind = limit["limit"].replace("_", " ") if limit["limit"] else "limit type not stated"
        retry = f"; retry in {limit['retry_in_s']:g} s" if limit["retry_in_s"] is not None else ""
        head += f" ({kind}" + (f": {', '.join(facts)}" if facts else "") + f"{retry})"
    return f"{head}, {_attempts_text(info)}"


def try_again_in(info: dict) -> float | None:
    """The provider's own try-again delay for a 429 (message first, then retry-after)."""
    limit = info.get("rate_limit") or {}
    return (
        limit.get("retry_in_s")
        if limit.get("retry_in_s") is not None
        else limit.get("retry_after_s")
    )


def model_output(content: str) -> dict:
    """The model's structured output for developer-only diagnostics: sentences (text,
    factual flag, citations) and the abstain flag; only `parsed: false` if unparseable."""
    try:
        answer = RAGAnswer.model_validate_json(content)
    except (ValidationError, ValueError):
        return {"parsed": False}
    return {
        "parsed": True,
        "abstain": answer.abstain,
        "sentences": [
            {"text": s.text, "is_factual": s.is_factual, "citations": list(s.citations)}
            for s in answer.sentences
        ],
    }


@dataclass(frozen=True)
class Limits:
    tpm: int = 8000
    rpd: int = 1000
    max_requests: int | None = None  # cap for this invocation
    output_tokens: int = 2048  # llm_max_completion_tokens

    def as_dict(self) -> dict:
        return {
            "tpm": self.tpm,
            "rpd": self.rpd,
            "max_requests": self.max_requests,
            "output_tokens": self.output_tokens,
        }


class Pacer:
    """Waits before calls and stops before records; counts this invocation's usage."""

    def __init__(
        self,
        limits: Limits,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.limits = limits
        self._clock, self._sleep, self._should_stop = clock, sleep, should_stop
        self.requests = 0  # HTTP requests made in this invocation
        self.wait_s = 0.0
        self._window: deque[tuple[float, int]] = deque()  # (time, tokens) per call
        self._headers: dict[str, str] | None = None  # last observed rate-limit headers
        self._seen_at = 0.0

    @staticmethod
    def estimate_prompt_tokens(messages: list[dict]) -> int:
        chars = sum(len(str(m.get("content") or "")) for m in messages)
        return math.ceil(chars / CHARS_PER_TOKEN)

    def _expire(self, now: float) -> None:
        while self._window and self._window[0][0] <= now - WINDOW_S:
            self._window.popleft()

    def wait_for(self, needed: int) -> tuple[float, str]:
        """(seconds to wait before a call needing `needed` tokens, basis)."""
        now = self._clock()
        h = self._headers or {}
        remaining = parse_count(h.get("remaining_tokens"))
        reset = parse_duration(h.get("reset_tokens"))
        if remaining is not None and reset is not None:
            left = reset - (now - self._seen_at)
            if remaining >= needed or left <= 0:
                return 0.0, "headers"
            return left + SAFETY_S, "headers"
        self._expire(now)
        used = sum(tokens for _, tokens in self._window)
        if used + needed <= self.limits.tpm or not self._window:
            return 0.0, "window"
        excess, freed = used + needed - self.limits.tpm, 0
        for at, tokens in self._window:  # oldest first: wait until enough has left
            freed += tokens
            if freed >= excess:
                return max(0.0, at + WINDOW_S - now) + SAFETY_S, "window"
        # `needed` alone exceeds the limit: wait until the window is empty
        return max(0.0, self._window[-1][0] + WINDOW_S - now) + SAFETY_S, "window"

    def _wait(self, seconds: float) -> None:
        end = self._clock() + seconds
        while (left := end - self._clock()) > 0:
            if self._should_stop():
                raise StopRequested("stop requested while waiting for the token limit")
            self._sleep(min(left, WAIT_STEP_S))
        self.wait_s += seconds

    def before_call(self, messages: list[dict]) -> dict:
        estimate = self.estimate_prompt_tokens(messages)
        needed = estimate + self.limits.output_tokens
        wait, basis = self.wait_for(needed)
        if wait > 0:
            self._wait(wait)
        return {
            "estimated_prompt_tokens": estimate,
            "needed_tokens": needed,
            "wait_s": round(wait, 2),
            "basis": basis,
        }

    def after_call(self, response: LLMResponse, needed: int) -> None:
        now = self._clock()
        self.requests += max(1, len(response.rate_limits))
        used = response.prompt_tokens + response.completion_tokens
        self._window.append((now, used or needed))
        self._headers = response.rate_limits[-1] if response.rate_limits else None
        self._seen_at = now

    def after_error(self, attempts: int, needed: int) -> None:
        """The provider raised: count its attempts (as it counted them, or the retry
        policy's maximum), assume the call used its full budget and fall back to the
        own window."""
        self.requests += attempts
        self._window.append((self._clock(), needed))
        self._headers = None

    def budget_stop(self, need: int = REQUESTS_PER_RECORD) -> str | None:
        """Why the next record must not start (None: it may). `need`: the most requests
        the record can use (default: an answer and its one retry)."""
        cap = self.limits.max_requests
        if cap is not None and self.requests + need > cap:
            return f"--max-requests {cap} would be exceeded ({self.requests} used)"
        remaining = parse_count((self._headers or {}).get("remaining_requests"))
        if remaining is not None:
            if remaining < need:
                reset = (self._headers or {}).get("reset_requests", "unavailable")
                return f"daily request limit: {remaining} remaining (resets in {reset})"
            return None
        if self.requests + need > self.limits.rpd:
            return f"--rpd {self.limits.rpd} would be exceeded ({self.requests} used by this run)"
        return None

    def requests_reset_in(self) -> float | None:
        """Seconds until the daily request limit resets, from the last headers."""
        reset = parse_duration((self._headers or {}).get("reset_requests"))
        if reset is None:
            return None
        return max(0.0, reset - (self._clock() - self._seen_at))


class PacedLLM:
    """LLMProvider wrapper: paces every call, records usage per record, and replaces
    provider error text with its sanitized summary before anyone else sees it."""

    def __init__(
        self,
        inner: object,
        pacer: Pacer,
        *,
        max_retries: int,
        capture_outputs: bool = False,
        keep_error_code: bool = False,
    ) -> None:
        self.inner = inner
        self.keep_error_code = keep_error_code  # the provider's short code, allow-listed
        self.model = inner.model
        self.pacer = pacer
        self.max_retries = max_retries  # the provider's transport retries
        self.capture_outputs = capture_outputs
        self.rate_limited: dict | None = None  # sanitized error after a persistent 429
        self.daily_limited: dict | None = None  # sanitized error after a daily-limit 429
        self.totals = dict.fromkeys(
            (
                "calls",
                "requests",
                "prompt_tokens",
                "completion_tokens",
                "http_429",
                "transport_retries",
            ),
            0,
        )
        self._calls: list[dict] = []
        self._outputs: list[dict | None] = []

    def start_record(self) -> None:
        self._calls, self._outputs = [], []
        self.rate_limited = self.daily_limited = None

    def usage(self) -> dict:
        return {
            "calls": [dict(c) for c in self._calls],
            "requests": sum(c["requests"] for c in self._calls),
            "wait_s": round(sum(c["wait_s"] for c in self._calls), 2),
        }

    def outputs(self) -> list[dict | None]:
        """Per call of the current record: the model's parsed output (capture_outputs),
        None for a failed call or when not capturing. Diagnostics only."""
        return list(self._outputs)

    def _count(self, call: dict) -> None:
        t = self.totals
        t["calls"] += 1
        t["requests"] += call["requests"]
        t["prompt_tokens"] += call["prompt_tokens"] or 0
        t["completion_tokens"] += call["completion_tokens"] or 0
        t["http_429"] += call["http_statuses"].count("429")
        t["transport_retries"] += call["transport_retries"] or 0

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        plan = self.pacer.before_call(messages)
        call = {
            **plan,
            "requests": 0,
            "attempts": None,  # HTTP attempts the provider counted
            "http_statuses": [],
            "transport_retries": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "error": None,
        }
        self._calls.append(call)
        self._outputs.append(None)
        before = self.pacer.requests
        try:
            response = self.inner.complete_json(messages, schema, name)
        except LLMError as exc:
            info = sanitize_provider_error(
                str(exc),
                max_retries=self.max_retries,
                attempts=exc.attempts,
                observed=exc.observed,
                code=exc.code if self.keep_error_code else None,
            )
            counted = info.get("attempts")
            self.pacer.after_error(counted or info["max_attempts_policy"], plan["needed_tokens"])
            call["requests"] = self.pacer.requests - before
            call["attempts"] = counted
            call["http_statuses"] = info["http_statuses"]
            call["transport_retries"] = counted - 1 if counted else None
            call["error"] = info
            self._count(call)
            if info["daily_limit"]:
                self.daily_limited = info
            elif info["persistent_429"]:
                self.rate_limited = info
            # The original text (and its traceback context) goes no further.
            raise LLMError(describe_error(info), code=info.get("error_code")) from None
        self.pacer.after_call(response, plan["needed_tokens"])
        call["requests"] = self.pacer.requests - before
        call["attempts"] = response.transport_retries + 1
        call["http_statuses"] = [
            str(rl.get("status", "unavailable")) for rl in response.rate_limits
        ]
        call["transport_retries"] = response.transport_retries
        call["prompt_tokens"] = response.prompt_tokens
        call["completion_tokens"] = response.completion_tokens
        self._count(call)
        if self.capture_outputs:
            self._outputs[-1] = model_output(response.content)
        return response

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()
