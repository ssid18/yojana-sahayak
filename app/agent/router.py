"""Which way a new message goes: a question about a scheme, an eligibility check, or neither.

The router only labels the message. Code picks the scheme (`detect_schemes`) and asks when
it is unclear. Replies to the bot's follow-up questions never reach the router.
"""

from enum import Enum
from typing import Protocol


class Route(Enum):
    INFO = "info"
    ELIGIBILITY = "eligibility"
    OUT_OF_SCOPE = "out_of_scope"


class RouterError(RuntimeError):
    """The message could not be labelled (provider error or unusable output)."""


class Router(Protocol):
    def route(self, message: str) -> Route: ...
