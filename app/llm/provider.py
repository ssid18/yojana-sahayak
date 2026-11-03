"""LLM provider interface + Groq implementation (context.md §8, D11, D12).

- Structured output only: `response_format` = strict JSON schema (constrained decoding).
  Groq documents strict mode for openai/gpt-oss-120b and -20b; streaming and tool use
  are not supported with it, and neither is used here.
- Transport retries (429 / 5xx / network) with backoff, honouring `retry-after`, then
  `LLMError`. These are separate from the single *answer* retry in app/rag/answer.py.
- The API key is sent only in the Authorization header and never appears in logs,
  exceptions or return values.
"""

import time
from collections.abc import Callable
from typing import Protocol

import httpx
from pydantic import BaseModel

from app.config import Settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The provider could not produce a response (not an answer-quality problem)."""


class LLMResponse(BaseModel):
    content: str  # raw JSON text, validated by the caller
    model: str
    finish_reason: str | None = None
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    transport_retries: int = 0


class LLMProvider(Protocol):
    model: str

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse: ...


class GroqProvider:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value():
            raise LLMError("GROQ_API_KEY is not set")
        self._key = settings.groq_api_key.get_secret_value()
        self.model = settings.groq_model
        self._s = settings
        self._sleep = sleep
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
        while True:
            started = time.perf_counter()
            try:
                resp = self._http.post(GROQ_URL, json=body, headers=headers)
            except httpx.HTTPError as exc:
                if retries >= self._s.llm_max_retries:
                    raise LLMError(f"Groq request failed: {type(exc).__name__}") from None
                retries += 1
                self._sleep(min(2**retries, 30))
                continue
            latency = time.perf_counter() - started
            if resp.status_code in RETRY_STATUS and retries < self._s.llm_max_retries:
                retries += 1
                self._sleep(self._retry_after(resp, retries))
                continue
            if resp.status_code != 200:
                raise LLMError(self._clean(f"Groq HTTP {resp.status_code}: {self._error(resp)}"))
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
            )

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

    def close(self) -> None:
        self._http.close()
