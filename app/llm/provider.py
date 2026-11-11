"""LLM provider interface + Groq implementation.

- Structured output only: `response_format` = strict JSON schema (constrained decoding).
  Groq documents strict mode for openai/gpt-oss-120b and -20b; streaming and tool use
  are not supported with it, and neither is used here.
- Transport retries (429 / 5xx / network) with backoff, honouring `retry-after`, then
  `LLMError`. These are separate from the single *answer* retry in app/rag/answer.py.
- The API key is sent only in the Authorization header and never appears in logs,
  exceptions or return values.
- Rate-limit headers (Groq's documented x-ratelimit-* and retry-after) are read from
  every response and logged as `groq_rate_limit`; a missing header is recorded as
  "unavailable". Only these allow-listed headers are read: never credentials, the
  Authorization header, request bodies or any other header.
- Optional `should_retry(response)`: consulted before retrying a 429 / 5xx; returning
  False raises at once, without sleeping. Not set (the default) = always retry, as before.
- An `LLMError` raised after HTTP attempts carries the counted `attempts` and the
  allow-listed headers observed on each one (`observed`), for callers that report them.
- An error response's short machine code (Groq's `error.code`, e.g. "json_validate_failed")
  is kept as `LLMError.code` only if it is lowercase letters and underscores, at most 40
  characters. Nothing else from the error body is kept on the error object; in
  particular `failed_generation` is never read.
"""

import re
import time
from collections.abc import Callable
from typing import Protocol

import httpx
from pydantic import BaseModel

from app.config import Settings
from app.logging_config import get_logger

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRY_STATUS = {429, 500, 502, 503, 504}
UNAVAILABLE = "unavailable"
ERROR_CODE = re.compile(r"[a-z_]{1,40}")
# Groq's documented rate-limit headers -> short names used in logs and reports.
RATE_LIMIT_HEADERS = {
    "x-ratelimit-limit-requests": "limit_requests",  # requests per day
    "x-ratelimit-limit-tokens": "limit_tokens",  # tokens per minute
    "x-ratelimit-remaining-requests": "remaining_requests",
    "x-ratelimit-remaining-tokens": "remaining_tokens",
    "x-ratelimit-reset-requests": "reset_requests",
    "x-ratelimit-reset-tokens": "reset_tokens",
    "retry-after": "retry_after",  # only sent with 429
}
log = get_logger(__name__)


def rate_limit_info(headers: httpx.Headers | None) -> dict[str, str]:
    """Allow-listed rate-limit headers; missing ones (or no response) -> "unavailable"."""
    info: dict[str, str] = {}
    for header, name in RATE_LIMIT_HEADERS.items():
        value = headers.get(header) if headers is not None else None
        info[name] = value.strip()[:40] if value and value.strip() else UNAVAILABLE
    return info


class LLMError(RuntimeError):
    """The provider could not produce a response (not an answer-quality problem).

    `attempts` / `observed`: HTTP attempts actually made and the allow-listed headers seen
    on each (None / [] when the error came before any request, e.g. a missing key).
    `code`: the provider's short error code, already allow-listed (`ERROR_CODE`), or None."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int | None = None,
        observed: list | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.observed: list[dict[str, str]] = list(observed or [])
        self.code = safe_error_code(code)


def safe_error_code(code: object) -> str | None:
    """The code if it is lowercase letters and underscores, at most 40 characters."""
    return code if isinstance(code, str) and ERROR_CODE.fullmatch(code) else None


class LLMResponse(BaseModel):
    content: str  # raw JSON text, validated by the caller
    model: str
    finish_reason: str | None = None
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    transport_retries: int = 0
    rate_limits: list[dict[str, str]] = []  # one entry per HTTP attempt, incl. 429s


class LLMProvider(Protocol):
    model: str

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse: ...


class GroqProvider:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        should_retry: Callable[[httpx.Response], bool] | None = None,
    ) -> None:
        if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value():
            raise LLMError("GROQ_API_KEY is not set")
        self._key = settings.groq_api_key.get_secret_value()
        self.model = settings.groq_model
        self._s = settings
        self._sleep = sleep
        self._should_retry = should_retry
        self._http = httpx.Client(timeout=settings.llm_timeout_s, transport=transport)

    def _clean(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self._s.llm_temperature,
            "max_completion_tokens": self._s.llm_max_completion_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
        }
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self._s.llm_reasoning_effort
            body["include_reasoning"] = False
        headers = {"Authorization": f"Bearer {self._key}"}
        retries = 0
        observed: list[dict[str, str]] = []
        while True:
            started = time.perf_counter()
            try:
                resp = self._http.post(GROQ_URL, json=body, headers=headers)
            except httpx.HTTPError as exc:
                observed.append(self._observe(None, retries))
                if retries >= self._s.llm_max_retries:
                    raise LLMError(
                        f"Groq request failed: {type(exc).__name__}",
                        attempts=retries + 1,
                        observed=observed,
                    ) from None
                retries += 1
                self._sleep(min(2**retries, 30))
                continue
            latency = time.perf_counter() - started
            observed.append(self._observe(resp, retries))
            if (
                resp.status_code in RETRY_STATUS
                and retries < self._s.llm_max_retries
                and (self._should_retry is None or self._should_retry(resp))
            ):
                retries += 1
                self._sleep(self._retry_after(resp, retries))
                continue
            if resp.status_code != 200:
                raise LLMError(
                    self._clean(f"Groq HTTP {resp.status_code}: {self._error(resp)}"),
                    attempts=retries + 1,
                    observed=observed,
                    code=self._error_code(resp),
                )
            data = resp.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return LLMResponse(
                content=choice["message"].get("content") or "",
                model=data.get("model", self.model),
                finish_reason=choice.get("finish_reason"),
                latency_s=round(latency, 2),
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens", 0
                ),
                transport_retries=retries,
                rate_limits=observed,
            )

    def _observe(self, resp: httpx.Response | None, attempt: int) -> dict[str, str]:
        info = {
            "status": str(resp.status_code) if resp is not None else "no_response",
            **rate_limit_info(resp.headers if resp is not None else None),
        }
        log.info("groq_rate_limit", model=self.model, http_attempt=attempt + 1, **info)
        return info

    @staticmethod
    def _retry_after(resp: httpx.Response, attempt: int) -> float:
        try:
            return min(float(resp.headers.get("retry-after", "")), 60.0)
        except ValueError:
            return float(min(2**attempt, 30))

    @staticmethod
    def _error(resp: httpx.Response) -> str:
        try:
            err = resp.json().get("error", {})
            return str(err.get("message") or err)[:300]
        except ValueError:
            return resp.text[:300]

    @staticmethod
    def _error_code(resp: httpx.Response) -> str | None:
        """Only `error.code`, allow-listed; the rest of the body is not read here."""
        try:
            err = resp.json().get("error")
        except (ValueError, AttributeError):
            return None
        return safe_error_code(err.get("code")) if isinstance(err, dict) else None

    def close(self) -> None:
        self._http.close()
