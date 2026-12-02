"""Answers to questions about a scheme, as chat text (user-facing parts only)."""

import pytest

from app.agent.answering import AnswerUnavailable, RagAnswerer, render_answer
from app.rag.answer import ABSTAIN_MESSAGE, AnswerResult, Citation, FinalSentence, SourceNotice
from app.rag.citations import IntegrityWarning


def result(**kwargs) -> AnswerResult:  # noqa: ANN003
    return AnswerResult(question="q", **kwargs)


ANSWERED = result(
    status="answered",
    sentences=[
        FinalSentence(
            text="PMAY-U: Test Scheme Alpha gives each member a blue card.",
            is_factual=True,
            chunk_ids=["c1"],
            citation_numbers=[1],
            scheme_id="pmay_u",
        ),
        FinalSentence(
            text="Ask your local office.",
            is_factual=False,
            chunk_ids=[],
            citation_numbers=[],
            scheme_id=None,
        ),
    ],
    citations=[
        Citation(
            number=1,
            chunk_id="c1",
            scheme_id="pmay_u",
            doc_id="doc_urban",
            document_title="Test document doc_urban",
            section="Test section",
            page_start=3,
            page_end=4,
            version=1,
            link="https://example.gov.in/doc_urban.pdf#page=3",
            last_checked="2026-11-03",
        )
    ],
    notices=[SourceNotice(doc_id="doc_urban", text="This test document is old.")],
    warnings=[IntegrityWarning(sentence=1, code="W1", detail="digit in a non-factual sentence")],
)


def test_answered() -> None:
    assert render_answer(ANSWERED) == (
        "Source notice: This test document is old.\n"
        "PMAY-U: Test Scheme Alpha gives each member a blue card. [1]\n"
        "Ask your local office.\n"
        "\n"
        "Sources:\n"
        "  [1] PMAY-U · Test document doc_urban · pp.3-4\n"
        "      https://example.gov.in/doc_urban.pdf#page=3"
    )


def test_a_source_without_a_link() -> None:
    citation = ANSWERED.citations[0].model_copy(update={"link": None, "page_end": 3})
    text = render_answer(ANSWERED.model_copy(update={"citations": [citation]}))
    assert text.endswith("  [1] PMAY-U · Test document doc_urban · p.3")


def test_developer_details_are_not_shown() -> None:
    text = render_answer(ANSWERED)
    assert "W1" not in text and "c1" not in text and "Test section" not in text


def test_abstained() -> None:
    abstained = result(status="abstained", abstain_source="model", abstain_reason="not covered")
    assert render_answer(abstained) == ABSTAIN_MESSAGE


def test_error() -> None:
    with pytest.raises(AnswerUnavailable):
        render_answer(result(status="error", error="HTTP 503"))


def test_adapter() -> None:
    seen = []
    answerer = RagAnswerer(lambda q: seen.append(q) or ANSWERED)
    assert answerer.answer("What is it?").endswith("pdf#page=3") and seen == ["What is it?"]
