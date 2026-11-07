"""Request pacing for full-mode eval runs. No live call is made here: this module only
decides when the wrapped provider may be called.

Limits assumed are the documented ones for the configured Groq model: 8,000 tokens per
minute (--tpm) and 1,000 requests per day (--rpd). Nothing else is assumed (no daily
token cap); a 429 that survives the provider's own retries stops the run instead.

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

Provider errors: the text a provider error carries (Groq's error body) is never kept.
`sanitize_provider_error` reads only allow-listed facts from it: HTTP status, an error
category, which rate limit was hit with its numbers and retry delay, and the attempts the
provider's retry policy implies. `PacedLLM` re-raises with that summary alone.

The clock and sleep are injectable, so tests never wait.
"""

import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from app.llm.provider import RETRY_STATUS, LLMError, LLMResponse

CHARS_PER_TOKEN = 3  # prompt estimate; the real count is logged next to it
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


def sanitize_provider_error(text: str, *, max_retries: int) -> dict:
    """Allow-listed facts from a provider error message; nothing else is kept.

    `attempts` follows the provider's retry policy: a 429, 5xx or network failure is
    raised only after `max_retries` retries; any other status fails on the first try."""
    status_match = _HTTP_STATUS.search(text)
    status = int(status_match.group(1)) if status_match else None
    network = _NETWORK.search(text) if status is None else None
    if text.strip() == MISSING_KEY:
        category = "missing_api_key"
    elif network:
        category = "network_error"
    else:
        category = _category(status)
    retried = network is not None or status in RETRY_STATUS
    attempts = max_retries + 1 if retried else 1
    info: dict = {
        "category": category,
        "http_status": status,
        "attempts": attempts,
        "retries": attempts - 1,
        "persistent_429": status == 429,
    }
    if network:
        info["exception"] = network.group(1)
    if status == 429:
        kind = _LIMIT_KIND.search(text)
        numbers = _LIMIT_NUMBERS.search(text)
        retry = _RETRY_IN.search(text)
        info["rate_limit"] = {
            "limit": LIMIT_KINDS[kind.group(1)] if kind else None,
            "limit_value": int(numbers.group(1)) if numbers else None,
            "used": int(numbers.group(2)) if numbers else None,
            "requested": int(numbers.group(3)) if numbers else None,
            "retry_in_s": parse_duration(retry.group(1)) if retry else None,
        }
    return info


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
    return f"{head}, {info['attempts']} attempt(s)"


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
        """The provider raised: its headers are lost, so count every attempt it may have
        made, assume the call used its full budget and fall back to the own window."""
        self.requests += attempts
        self._window.append((self._clock(), needed))
        self._headers = None

    def budget_stop(self) -> str | None:
        """Why the next record must not start (None: it may)."""
        need = REQUESTS_PER_RECORD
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

    def __init__(self, inner: object, pacer: Pacer, *, max_retries: int) -> None:
        self.inner = inner
        self.model = inner.model
        self.pacer = pacer
        self.max_retries = max_retries  # the provider's transport retries
        self.rate_limited: dict | None = None  # sanitized error after a persistent 429
        self._calls: list[dict] = []

    def start_record(self) -> None:
        self._calls, self.rate_limited = [], None

    def usage(self) -> dict:
        return {
            "calls": [dict(c) for c in self._calls],
            "requests": sum(c["requests"] for c in self._calls),
            "wait_s": round(sum(c["wait_s"] for c in self._calls), 2),
        }

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        plan = self.pacer.before_call(messages)
        call = {**plan, "requests": 0, "prompt_tokens": None, "error": None}
        self._calls.append(call)
        before = self.pacer.requests
        try:
            response = self.inner.complete_json(messages, schema, name)
        except LLMError as exc:
            info = sanitize_provider_error(str(exc), max_retries=self.max_retries)
            self.pacer.after_error(info["attempts"], plan["needed_tokens"])
            call["requests"] = self.pacer.requests - before
            call["error"] = info
            if info["persistent_429"]:
                self.rate_limited = info
            # The original text (and its traceback context) goes no further.
            raise LLMError(describe_error(info)) from None
        self.pacer.after_call(response, plan["needed_tokens"])
        call["requests"] = self.pacer.requests - before
        call["prompt_tokens"] = response.prompt_tokens
        return response

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()
