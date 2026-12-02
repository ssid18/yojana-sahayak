"""A conversation: sessions in memory, one graph pass per message.

Privacy: answers live only in the in-memory session and are forgotten when a check ends,
after `chat_session_idle_minutes` without messages, on `/reset`, or when the process
exits. The log records which steps ran, never message text or answers. LangSmith tracing
would send the graph state, answers included, to a third party, so it is refused.
"""

import os
import time
from collections.abc import Callable, Mapping

from app.agent.answering import Answerer
from app.agent.graph import build_graph
from app.agent.router import Router
from app.agent.sessions import SessionStore
from app.config import Settings
from app.eligibility.loader import RuleBook, load_rules
from app.eligibility.report import SCHEMES
from app.logging_config import get_logger

log = get_logger(__name__)

TRACING_VARIABLES = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)


class TracingEnabledError(RuntimeError):
    pass


def refuse_tracing(environ: Mapping[str, str] = os.environ) -> None:
    on = [v for v in TRACING_VARIABLES if environ.get(v, "").strip().lower() in ("1", "true")]
    if on:
        raise TracingEnabledError(
            f"{', '.join(on)} is set: tracing would send the chat state, including answers, "
            "to LangSmith. Unset it to run the chat."
        )


def load_books() -> dict[str, RuleBook]:
    return {scheme: load_rules(scheme) for scheme in SCHEMES}


class Conversation:
    def __init__(
        self,
        *,
        router: Router,
        answerer: Answerer,
        books: Mapping[str, RuleBook],
        max_questions: int,
        idle_minutes: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        refuse_tracing()
        self._sessions = SessionStore(idle_minutes * 60, clock)
        self._graph = build_graph(router, answerer, books, max_questions)

    @classmethod
    def from_settings(
        cls, settings: Settings, *, router: Router, answerer: Answerer
    ) -> "Conversation":
        return cls(
            router=router,
            answerer=answerer,
            books=load_books(),
            max_questions=settings.chat_max_questions,
            idle_minutes=settings.chat_session_idle_minutes,
        )

    def handle(self, session_id: str, text: str) -> list[str]:
        """The bot's messages in reply to one incoming message."""
        session = self._sessions.get(session_id)
        state = self._graph.invoke(
            {"text": text, "session": session, "out": [], "steps": []},
            config={"callbacks": []},
        )
        new = state["session"]
        if state.get("forget") or not new.checking:
            self._sessions.drop(session_id)  # nothing worth keeping outside a check
        else:
            self._sessions.put(session_id, new)
        log.info(
            "chat_message",
            steps=state["steps"],
            scheme=new.scheme,
            questions=new.questions,
            checking=new.checking,
        )
        return state["out"]

    @property
    def open_sessions(self) -> int:
        return len(self._sessions)
