"""ask.py rendering: links from payloads only, chunks grouped by scheme, integrity view."""

from datetime import date

from app.rag.answer import answer_question
from scripts.ask import render
from tests.rag_fakes import FakeLLM, FakeRetriever, answer_json, lookup_from, manifest, payload

U1 = payload("u1", "pmay_u", page=7)
G1 = payload("g1", "pmay_g", text="Test Scheme Beta lists three checks.", page=2)
K1 = payload("k1", "pm_kisan", text="Test Scheme Gamma pays in parts.", page=4)
NO_URL = payload("u9", "pmay_u", source_url="http://insecure.example/doc.pdf")
U2 = payload("u2", "pmay_u", text="Test Scheme Alpha closes on Friday.", page=8)
NOTICES = {"doc_urban": "Test notice."}


def result(llm: FakeLLM, question: str, chunks=None, notices=None):  # noqa: ANN001, ANN201
    chunks = chunks or [U1, G1, K1]
    return answer_question(
        question,
        retriever=FakeRetriever(chunks),
        llm=llm,
        lookup=lookup_from(*chunks),
        manifest=manifest(),
        today=date(2026, 11, 3),
        notices=notices,
    )


def test_render_shows_answer_links_grouped_chunks_and_integrity() -> None:
    bad = answer_json(("Members get a blue card.", True, ["u1"]), ("Red car.", True, ["fake"]))
    good = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("There are three checks.", True, ["g1"]),
        ("Limits like ₹3 lakh are not covered.", False, []),
    )
    text = render(result(FakeLLM(bad, good), "Who is eligible for a house?"))
    assert "Scope: no scheme named" in text and "queried: pm_kisan, pmay_g, pmay_u" in text
    assert "PMAY-U: Members get a blue card. [1]" in text
    assert "https://example.gov.in/doc_urban.pdf#page=7 (source last checked 2026-11-03)" in text
    assert "  pmay_g: 1 in final set (1 candidates)" in text
    assert "cited [2]" in text
    assert "Attempt 1: invalid" in text and "R2 fake" in text and "Retry: yes" in text
    assert "Label added to sentence 1: PMAY-U" in text
    assert "Warning (final answer), sentence 3: W1" in text


def test_render_never_invents_a_link() -> None:
    llm = FakeLLM(answer_json(("Members get a blue card.", True, ["u9"])))
    text = render(result(llm, "PMAY-U card?", chunks=[NO_URL]))
    assert "link unavailable" in text and "#page=" not in text


def test_render_abstention_without_llm() -> None:
    text = render(result(FakeLLM(), "What does PM-JAY cover?"))
    assert "Status: ABSTAINED (not_indexed)" in text
    assert "Named but not indexed: pm_jay" in text and "LLM not called." in text


def test_render_shows_source_notices_and_rate_limits() -> None:
    from app.llm.provider import LLMResponse

    class RateLLM(FakeLLM):
        def complete_json(self, messages, schema, name):  # noqa: ANN001, ANN201
            resp = super().complete_json(messages, schema, name)
            info = {
                "status": "200",
                "limit_requests": "1000",
                "limit_tokens": "8000",
                "remaining_requests": "990",
                "remaining_tokens": "unavailable",
                "reset_requests": "1m2s",
                "reset_tokens": "unavailable",
                "retry_after": "unavailable",
            }
            return LLMResponse(**{**resp.model_dump(), "rate_limits": [info]})

    llm = RateLLM(answer_json(("Members get a blue card.", True, ["u1"])))
    r = answer_question(
        "PMAY-U card?",
        retriever=FakeRetriever([U1]),
        llm=llm,
        lookup=lookup_from(U1),
        manifest=manifest(),
        today=date(2026, 11, 3),
        notices={"doc_urban": "Test notice."},
    )
    text = render(r)
    assert "Source notices (from sources.csv, not model output):" in text
    assert "doc_urban: Test notice." in text
    assert "rate limit (HTTP 200): remaining 990 req / 1000 per day, unavailable tok" in text


def test_render_shows_the_notice_before_the_answer_once_per_document() -> None:
    llm = FakeLLM(
        answer_json(
            ("Members get a blue card.", True, ["u1"]), ("It closes on Friday.", True, ["u2"])
        )
    )
    text = render(result(llm, "PMAY-U card?", chunks=[U1, U2], notices=NOTICES))
    notice = "  doc_urban: Test notice."
    assert text.count("Source notices (from sources.csv, not model output):") == 1
    assert text.count(notice) == 1  # both citations are from doc_urban -> one notice
    assert text.index(notice) < text.index("Answer:") < text.index("Members get a blue card. [1]")
    assert text.index("Members get a blue card. [1]") < text.index("It closes on Friday. [2]")


def test_render_shows_no_notice_on_abstention() -> None:
    bad = answer_json(("Red car.", True, ["fake"]))
    abstained = [
        result(FakeLLM(answer_json(abstain=True, reason="x")), "PMAY-U card?", notices=NOTICES),
        result(FakeLLM(bad, bad), "PMAY-U card?", notices=NOTICES),  # integrity abstention
        result(FakeLLM(), "What does PM-JAY cover?", notices=NOTICES),  # not indexed, no LLM
    ]
    for r in abstained:
        text = render(r)
        assert "Status: ABSTAINED" in text
        assert "Source notices" not in text and "Test notice." not in text
