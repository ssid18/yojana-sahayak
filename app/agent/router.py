"""Which way a new message goes: a question about a scheme, an eligibility check, or neither.

The router only labels the message. Code picks the scheme (`detect_schemes`) and asks when
it is unclear. Replies to the bot's follow-up questions never reach the router.

`LLMRouter`: one strict-JSON call per message (prompt in app/prompts/<version>.md). The
message is passed as delimited data and cut to MAX_MESSAGE_CHARS; the output can only be
one of the three labels. Provider errors and unusable output raise RouterError, which the
chat answers with a fixed "try again later".
"""

import json
from enum import Enum
from typing import Protocol

from app.config import PROJECT_ROOT, Settings
from app.llm.provider import LLMError, LLMProvider, LLMResponse

PROMPT_DIR = PROJECT_ROOT / "app" / "prompts"
MAX_MESSAGE_CHARS = 2000


class Route(Enum):
    INFO = "info"
    ELIGIBILITY = "eligibility"
    OUT_OF_SCOPE = "out_of_scope"


class RouterError(RuntimeError):
    """The message could not be labelled (provider error or unusable output)."""


class Router(Protocol):
    def route(self, message: str) -> Route: ...


ROUTE_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": [r.value for r in Route]}},
    "required": ["route"],
    "additionalProperties": False,
}


def router_messages(message: str, version: str) -> list[dict]:
    system = (PROMPT_DIR / f"{version}.md").read_text(encoding="utf-8")
    user = f"Message:\n<<<\n{message[:MAX_MESSAGE_CHARS]}\n>>>"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def router_settings(settings: Settings) -> Settings:
    """The LLM settings for routing: the same model, with the router's reasoning effort and
    output limit."""
    return settings.model_copy(
        update={
            "llm_reasoning_effort": settings.router_reasoning_effort,
            "llm_max_completion_tokens": settings.router_max_completion_tokens,
        }
    )


class LLMRouter:
    def __init__(self, llm: LLMProvider, version: str) -> None:
        self._llm = llm
        self.version = version

    def classify(self, message: str) -> tuple[Route, LLMResponse]:
        try:
            response = self._llm.complete_json(
                router_messages(message, self.version), ROUTE_SCHEMA, "route"
            )
        except LLMError as exc:
            raise RouterError(f"provider error: {exc}") from None
        try:
            return Route(json.loads(response.content)["route"]), response
        except (ValueError, KeyError, TypeError):
            raise RouterError("unusable router output") from None

    def route(self, message: str) -> Route:
        return self.classify(message)[0]
