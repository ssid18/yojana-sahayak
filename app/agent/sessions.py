"""Per-session chat state, in memory only.

Nothing here is written to disk or logged. A session is forgotten after a period without
messages, on `/reset`, or when the process ends. Expired sessions are dropped on every
access, so their answers do not stay in memory.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

SCHEME = "scheme"  # pending: the scheme question


@dataclass(frozen=True)
class Session:
    """One person's conversation state. Immutable: every change makes a new one."""

    scheme: str | None = None  # the scheme being checked
    options: tuple[str, ...] = ()  # scheme_ids offered by the scheme question
    answers: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    pending: str | None = None  # attribute name, SCHEME, or None
    questions: int = 0  # bot questions in this check, repeats included

    @property
    def checking(self) -> bool:
        return self.pending is not None

    def __repr__(self) -> str:  # never show the answers
        return (
            f"Session(scheme={self.scheme!r}, pending={self.pending!r}, "
            f"questions={self.questions}, answers={len(self.answers)})"
        )


class SessionStore:
    def __init__(self, idle_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._idle = idle_seconds
        self._clock = clock
        self._sessions: dict[str, tuple[Session, float]] = {}

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, (_, seen) in self._sessions.items() if now - seen >= self._idle]:
            del self._sessions[key]

    def get(self, session_id: str) -> Session:
        self._expire()
        found = self._sessions.get(session_id)
        return found[0] if found else Session()

    def put(self, session_id: str, session: Session) -> None:
        self._expire()
        self._sessions[session_id] = (session, self._clock())

    def drop(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def __len__(self) -> int:
        self._expire()
        return len(self._sessions)
