"""Questions about a scheme: the existing answer pipeline, shown as chat text.

The pipeline is unchanged (one retrieval, at most two LLM calls, citations checked by code,
abstention by code). Only the user-facing parts of a result are shown: no integrity
details or warnings.
"""

from collections.abc import Callable
from typing import Protocol

from app.rag.answer import ABSTAIN_MESSAGE, AnswerResult
from app.retrieval.schemes import SCHEME_LABELS


class AnswerUnavailable(RuntimeError):
    """No answer could be produced (provider error); the chat says so."""


class Answerer(Protocol):
    def answer(self, question: str) -> str: ...


def _pages(start: int, end: int) -> str:
    return f"p.{start}" if start == end else f"pp.{start}-{end}"


def render_answer(result: AnswerResult) -> str:
    """Answer sentences with their citation numbers, then the sources. AnswerUnavailable on
    an error result."""
    if result.status == "error":
        raise AnswerUnavailable("the answer pipeline returned an error")
    if result.status == "abstained":
        return ABSTAIN_MESSAGE
    out = [f"Source notice: {n.text}" for n in result.notices]
    out += [
        f"{s.text} {''.join(f'[{n}]' for n in s.citation_numbers)}".rstrip()
        for s in result.sentences
    ]
    if result.citations:
        out += ["", "Sources:"]
        for c in result.citations:
            parts = [SCHEME_LABELS[c.scheme_id], c.document_title, _pages(c.page_start, c.page_end)]
            out.append(f"  [{c.number}] {' · '.join(parts)}")
            if c.link:
                out.append(f"      {c.link}")
    return "\n".join(out)


class RagAnswerer:
    """Adapts `answer_question` (with its retriever, model and index already set up)."""

    def __init__(self, ask: Callable[[str], AnswerResult]) -> None:
        self._ask = ask

    def answer(self, question: str) -> str:
        return render_answer(self._ask(question))
