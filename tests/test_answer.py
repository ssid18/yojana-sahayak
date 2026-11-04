"""Answer pipeline (§11): retry once, drop failing sentences, abstain, labels, warnings."""

from datetime import date

from app.rag.answer import answer_question, source_link
from tests.rag_fakes import (
    FakeLLM,
    FakeRetriever,
    answer_json,
    llm_error,
    lookup_from,
    manifest,
    payload,
)

U1 = payload("u1", "pmay_u", page=7)
U2 = payload("u2", "pmay_u", text="Test Scheme Alpha closes on Friday.", page=8)
G1 = payload("g1", "pmay_g", text="Test Scheme Beta lists three checks.", page=2)
K1 = payload("k1", "pm_kisan", text="Test Scheme Gamma pays in parts.", page=4)
ALL = [U1, U2, G1, K1]


def run(llm: FakeLLM, question: str = "Tell me about PMAY-U", chunks=None, **kw):  # noqa: ANN001, ANN201
    chunks = ALL if chunks is None else chunks
    return answer_question(
        question,
        retriever=FakeRetriever(chunks),
        llm=llm,
        lookup=lookup_from(*ALL),
        manifest=manifest(),
        today=date(2026, 11, 3),
        **kw,
    )


GOOD = answer_json(
    ("Members get a blue card.", True, ["u1"]), ("It closes on Friday.", True, ["u2"])
)


def test_valid_first_attempt_answers_without_retry() -> None:
    llm = FakeLLM(GOOD)
    r = run(llm)
    assert r.status == "answered" and not r.retried and len(llm.calls) == 1
    assert [s.citation_numbers for s in r.sentences] == [[1], [2]]
    assert r.citations[0].link == "https://example.gov.in/doc_urban.pdf#page=7"
    assert r.citations[0].last_checked == "2026-11-03"
    assert r.retrieval.queried == ["pmay_u"]  # scheme named in the question


def test_invalid_then_valid_uses_the_retry_with_violation_feedback() -> None:
    bad = answer_json(("Members get a blue card.", True, ["made_up_id"]))
    llm = FakeLLM(bad, GOOD)
    r = run(llm)
    assert r.status == "answered" and r.retried and len(llm.calls) == 2
    feedback = llm.calls[1][-1]["content"]
    assert "sentence 1 cites made_up_id, which does not exist" in feedback
    assert llm.calls[1][-2] == {"role": "assistant", "content": bad}
    assert [a.parsed for a in r.attempts] == [True, True] and r.dropped == []


def test_invalid_twice_drops_only_the_failing_sentences() -> None:
    bad = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("Everyone gets a red car.", True, ["fabricated"]),
        ("It closes on Friday.", True, []),
    )
    r = run(FakeLLM(bad, bad))
    assert r.status == "answered" and r.retried
    assert [s.text for s in r.sentences] == ["Members get a blue card."]
    assert [(d.sentence, d.rules) for d in r.dropped] == [(1, ["R2", "R3"]), (2, ["R1"])]


def test_abstains_when_no_valid_factual_sentence_remains() -> None:
    bad = answer_json(("Everyone gets a red car.", True, ["fabricated"]), ("Note.", False, []))
    r = run(FakeLLM(bad, bad))
    assert r.status == "abstained" and r.abstain_source == "integrity"
    assert r.sentences == [] and r.citations == []


def test_unparseable_twice_abstains_and_unparseable_then_valid_answers() -> None:
    r = run(FakeLLM("not json", '{"sentences": 1}'))
    assert r.status == "abstained" and r.abstain_source == "unparseable" and r.retried
    r = run(FakeLLM("not json", GOOD))
    assert r.status == "answered" and r.retried


def test_abstain_true_is_final_and_its_sentences_are_ignored() -> None:
    llm = FakeLLM(answer_json(("Made up.", True, ["x"]), abstain=True, reason="not in passages"))
    r = run(llm)
    assert r.status == "abstained" and r.abstain_source == "model"
    assert r.abstain_reason == "not in passages" and len(llm.calls) == 1


def test_empty_non_abstaining_answer_is_invalid_and_retried() -> None:
    llm = FakeLLM(answer_json(), GOOD)
    r = run(llm)
    assert r.retried and r.status == "answered"
    assert [f.rule for f in r.attempts[0].failures] == ["EMPTY"]


def test_no_retrieved_chunks_abstains_without_calling_the_llm() -> None:
    llm = FakeLLM()
    r = run(llm, chunks=[])
    assert r.status == "abstained" and r.abstain_source == "no_chunks" and llm.calls == []


def test_scheme_without_indexed_documents_abstains_without_the_llm() -> None:
    llm = FakeLLM()
    r = run(llm, question="What does Ayushman Bharat PM-JAY cover?")
    assert r.status == "abstained" and r.abstain_source == "not_indexed" and llm.calls == []
    assert r.retrieval.scope.not_indexed == ["pm_jay"]


def test_multi_scheme_answer_gets_labels_and_records_them() -> None:
    raw = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("PMAY-G: There are three checks.", True, ["g1"]),
    )
    r = run(FakeLLM(raw), question="Tell me about PMAY")
    assert r.status == "answered" and not r.retried
    assert [s.text for s in r.sentences] == [
        "PMAY-U: Members get a blue card.",
        "PMAY-G: There are three checks.",
    ]
    assert [(lc.sentence, lc.scheme_id) for lc in r.labels_added] == [(0, "pmay_u")]


def test_conflicting_label_is_rejected_then_corrected_by_the_retry() -> None:
    bad = answer_json(("PMAY-U: There are three checks.", True, ["g1"]))
    good = answer_json(("PMAY-G: There are three checks.", True, ["g1"]))
    r = run(FakeLLM(bad, good), question="Tell me about PMAY")
    assert r.status == "answered" and r.retried
    assert [f.rule for f in r.labels_rejected] == ["S2"]


def test_w1_warning_is_recorded_and_the_answer_is_still_accepted() -> None:
    raw = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("Amounts such as ₹3 lakh or 50% are not covered.", False, []),
    )
    llm = FakeLLM(raw)
    r = run(llm)
    assert r.status == "answered" and not r.retried and r.dropped == []
    assert len(llm.calls) == 1
    assert [(w.sentence, w.code) for w in r.warnings] == [(1, "W1")]
    assert len(r.sentences) == 2


def test_unscoped_question_passes_every_scheme_to_the_llm() -> None:
    llm = FakeLLM(answer_json(("Members get a blue card.", True, ["u1"])))
    r = run(llm, question="Who is eligible for a house?")
    assert r.retrieval.scope.mode == "unscoped"
    prompt = llm.calls[0][1]["content"]
    assert all(f"[chunk_id: {c}]" in prompt for c in ("u1", "u2", "g1", "k1"))
    assert "The question names no scheme" in prompt


def test_provider_error_is_an_error_not_an_answer() -> None:
    r = run(FakeLLM(llm_error()))
    assert r.status == "error" and "503" in r.error and r.sentences == []


def test_source_link_comes_only_from_payload_metadata() -> None:
    assert source_link("https://x.gov.in/a.pdf", 4) == "https://x.gov.in/a.pdf#page=4"
    assert source_link("", 4) is None and source_link("http://x.gov.in/a.pdf", 1) is None


# ---------------------------------------------------------------- staleness notices

NOTICE = "Test notice: this test document's stated period has ended."
NOTICES = {"doc_urban": NOTICE}


def test_notice_is_shown_once_when_its_document_is_cited_twice() -> None:
    r = run(FakeLLM(GOOD), notices=NOTICES)  # GOOD cites u1 and u2, both doc_urban
    assert r.status == "answered" and len(r.citations) == 2
    assert [(n.doc_id, n.text) for n in r.notices] == [("doc_urban", NOTICE)]


def test_notice_is_not_shown_when_its_document_is_not_cited() -> None:
    raw = answer_json(("There are three checks.", True, ["g1"]))
    r = run(FakeLLM(raw), question="Tell me about PMAY", notices=NOTICES)
    assert r.status == "answered" and r.notices == []


def test_notice_is_absent_on_abstention() -> None:
    llm = FakeLLM(answer_json(abstain=True, reason="not in passages"))
    r = run(llm, notices=NOTICES)
    assert r.status == "abstained" and r.notices == []
    bad = answer_json(("Red car.", True, ["fabricated"]))
    r = run(FakeLLM(bad, bad), notices=NOTICES)
    assert r.status == "abstained" and r.notices == []


def test_notice_does_not_change_validation() -> None:
    bad = answer_json(("Members get a blue card.", True, ["u1"]), ("Red car.", True, ["x"]))
    with_notice = run(FakeLLM(bad, bad), notices=NOTICES)
    without = run(FakeLLM(bad, bad))
    assert [a.failures for a in with_notice.attempts] == [a.failures for a in without.attempts]
    assert with_notice.dropped == without.dropped
    assert [s.text for s in with_notice.sentences] == [s.text for s in without.sentences]
    assert NOTICE not in " ".join(s.text for s in with_notice.sentences)  # never in the answer


# ---------------------------------------------------------------- prompt versions


def test_prompt_version_selects_the_prompt_file() -> None:
    from app.config import Settings
    from app.rag.answer import system_prompt

    v1 = system_prompt(date(2026, 11, 3), "answer_v1")
    v2 = system_prompt(date(2026, 11, 3), "answer_v2")
    assert "2026-11-03" in v1 and "2026-11-03" in v2 and "{labels}" not in v2
    assert "exclusion or deletion criteria" in v2 and "exclusion or deletion criteria" not in v1
    assert "does not establish the current rule" in v2 and "official portal" not in v1
    assert Settings(_env_file=None).llm_prompt_version == "answer_v2"
    llm = FakeLLM(GOOD)
    r = run(llm, prompt_version="answer_v1")
    assert r.prompt_version == "answer_v1" and llm.calls[0][0]["content"] == v1
