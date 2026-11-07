"""Provisional code-only checks, on results built by the real answer_question with the
fake LLM and retriever from tests/rag_fakes.py (fictional content, no model, no API)."""

from datetime import date
from typing import get_args

import pytest

from app.llm.provider import LLMResponse
from app.rag.answer import AnswerResult, FinalSentence, answer_question
from eval.checks import BEHAVIOUR_CRITERIA, literal_matches, provisional
from eval.dataset import Behaviour, EvalQuestion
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
GOOD = answer_json(
    ("Members get a blue card.", True, ["u1"]), ("It closes on Friday.", True, ["u2"])
)


def record(behaviour: str = "answer", **kw) -> EvalQuestion:  # noqa: ANN003
    no_facts = behaviour == "abstain"
    return EvalQuestion(
        **{
            "id": "d001",
            "question": "Tell me about PMAY-U",
            "language": "en",
            "script": "Latn",
            "expected_schemes": ["pmay_u"],
            "categories": ["single_fact"],
            "expected_behaviour": behaviour,
            "expected_key_facts": [] if no_facts else ["A fictional fact"],
            "must_not_contain": [],
            "expected_source_docs": [] if no_facts else ["doc_urban"],
            "gold_chunk_ids": [],
            "needs_verification": False,
            "notes": "",
            "status": "ready",
            "gold_mode": None,
        }
        | kw
    )


def answer(llm: object, question: str = "Tell me about PMAY-U", chunks=None, **kw) -> AnswerResult:  # noqa: ANN001, ANN003
    return answer_question(
        question,
        retriever=FakeRetriever(ALL if chunks is None else chunks),
        llm=llm,
        lookup=lookup_from(*ALL),
        manifest=manifest(),
        today=date(2026, 11, 3),
        **kw,
    )


def test_every_behaviour_has_its_judge_criteria() -> None:
    assert set(BEHAVIOUR_CRITERIA) == set(get_args(Behaviour))


def test_an_answer_is_a_non_abstention_with_criteria_left_for_the_judge() -> None:
    p = provisional(record(), answer(FakeLLM(GOOD)))
    assert p["abstention"] == {
        "classification": "non_abstention",
        "basis": "2 factual sentence(s) with validated citations",
    }
    assert p["blocking"] == [] and p["judge_required"] == ["key_facts", "citation_support"]
    assert p["schemes"] == {
        "expected": ["pmay_u"],
        "cited": ["pmay_u"],
        "missing": [],
        "unexpected": [],
    }
    assert p["integrity"] == {
        "llm_called": True,
        "attempts": 1,
        "retried": False,
        "unparseable_attempts": 0,
        "dropped": 0,
        "dropped_by_rule": {},
        "labels_added": 0,
        "labels_rejected": 0,
        "w1_warnings": 0,
        "finish_reasons": [None],
        "length_finishes": 0,
        "transport_retries": 0,
        "http_429": 0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "reasoning_tokens": 0,
    }


BAD = answer_json(("Everyone gets a red car.", True, ["fabricated"]), ("Note.", False, []))
ABSTAIN_CASES = [  # (source, how the pipeline gets there)
    ("not_indexed", {"llm": FakeLLM(), "question": "What does PM-JAY cover?"}),
    ("no_chunks", {"llm": FakeLLM(), "chunks": []}),
    ("model", {"llm": FakeLLM(answer_json(abstain=True, reason="not in the passages"))}),
    ("unparseable", {"llm": FakeLLM("not json", "still not json")}),
    ("integrity", {"llm": FakeLLM(BAD, BAD)}),
    ("no_factual", {"llm": FakeLLM(answer_json(("Please check the portal.", False, [])))}),
]


@pytest.mark.parametrize(("source", "how"), ABSTAIN_CASES, ids=[c[0] for c in ABSTAIN_CASES])
def test_every_pipeline_abstention_is_an_abstention(source: str, how: dict) -> None:
    result = answer(**how)
    assert result.abstain_source == source
    on_answerable = provisional(record(), result)
    assert on_answerable["abstention"] == {
        "classification": "abstention",
        "basis": f"pipeline abstained ({source})",
    }
    assert on_answerable["blocking"] == ["abstained_on_answerable"]
    assert on_answerable["judge_required"] == [] and on_answerable["schemes"] is None
    assert provisional(record("abstain"), result)["blocking"] == []
    assert provisional(record("follow_up"), result)["blocking"] == ["abstained_on_follow_up"]


def test_a_provider_error_is_excluded_not_judged() -> None:
    p = provisional(record("abstain"), answer(FakeLLM(llm_error())))
    assert p["abstention"]["classification"] == "excluded_error"
    assert p["blocking"] == [] and p["judge_required"] == []


def test_answering_an_abstain_record_is_decided_by_code() -> None:
    p = provisional(record("abstain", must_not_contain=["blue card"]), answer(FakeLLM(GOOD)))
    assert p["blocking"] == ["answered_on_abstain_record"]
    assert p["judge_required"] == ["citation_support"]  # only citation precision is left
    assert p["must_not_contain"][0]["literal_match"]


def test_an_answer_without_factual_sentences_goes_to_the_judge() -> None:
    # The pipeline itself abstains in this case (no_factual); the check is still defined.
    result = AnswerResult(
        question="q",
        status="answered",
        sentences=[
            FinalSentence(
                text="Please check the portal.",
                is_factual=False,
                chunk_ids=[],
                citation_numbers=[],
                scheme_id=None,
            )
        ],
    )
    p = provisional(record("abstain"), result)
    assert p["abstention"]["classification"] == "needs_judge"
    assert p["blocking"] == [] and p["judge_required"] == ["abstention_classification"]


def test_a_notice_for_an_expected_document_covers_the_period_ended_statement() -> None:
    stale = record("answer_with_staleness", must_not_contain=["is not eligible"])
    shown = answer(FakeLLM(GOOD), notices={"doc_urban": "This period has ended."})
    p = provisional(stale, shown)
    assert p["staleness"] == {
        "notices_shown": ["doc_urban"],
        "applies": True,
        "notice_for_expected_docs": ["doc_urban"],
    }
    assert p["judge_required"] == [
        "key_facts",
        "no_current_decision_from_expired_rule",
        "must_not_contain",
        "citation_support",
    ]
    other_doc = answer(FakeLLM(GOOD), notices={"doc_gramin": "Another notice."})
    p = provisional(stale, other_doc)
    assert p["staleness"]["notices_shown"] == []  # doc_gramin was not cited
    assert "period_ended_statement" in p["judge_required"]
    assert provisional(record(), shown)["staleness"]["notice_for_expected_docs"] is None


def test_per_scheme_answers_report_cited_missing_and_unlabelled_schemes() -> None:
    expected = ["pm_kisan", "pmay_g", "pmay_u"]
    both = answer_json(
        ("Members get a blue card.", True, ["u1"]), ("It lists three checks.", True, ["g1"])
    )
    p = provisional(
        record("per_scheme", expected_schemes=expected),
        answer(FakeLLM(both), question="Tell me about PMAY"),
    )
    assert p["schemes"] == {
        "expected": expected,
        "cited": ["pmay_g", "pmay_u"],
        "missing": ["pm_kisan"],
        "unexpected": [],
        "one_scheme_per_factual_sentence": True,
        "factual_sentences_without_label": [],  # labels were added from the citations
    }
    single = provisional(
        record("per_scheme", expected_schemes=["pmay_g", "pmay_u"]),
        answer(FakeLLM(GOOD), question="Tell me about PMAY"),
    )
    assert single["schemes"]["missing"] == ["pmay_g"]
    assert single["schemes"]["factual_sentences_without_label"] == [0, 1]  # no label added
    unexpected = provisional(record(expected_schemes=["pmay_g"]), answer(FakeLLM(GOOD)))
    assert unexpected["schemes"]["unexpected"] == ["pmay_u"]


def test_literal_matches_ignore_case_spacing_and_unicode_form() -> None:
    items = [
        "₹10,000",
        "two-wheeler",
        "रेफ्रिजरेटर",
        "क़र",  # QA with nukta, precomposed
        "presented as currently applicable",  # descriptive: left for the judge
    ]
    sentences = [
        "The limit is ₹10,000 a month.",
        "A TWO-WHEELER   owner is excluded.",
        "जिनके पास रेफ्रिजरेटर है",
        "क़र",  # the same letters, decomposed
    ]
    assert [(m["literal_match"], m["sentences"]) for m in literal_matches(items, sentences)] == [
        (True, [0]),
        (True, [1]),
        (True, [2]),
        (True, [3]),
        (False, []),
    ]
    assert literal_matches(["₹10,000"], ["₹ 10,000"])[0]["literal_match"] is False  # literal only


class DetailedLLM:
    """Scripted outputs with finish reasons, retries, 429s and reasoning tokens."""

    model = "fake-llm"

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs)

    def complete_json(self, messages: list[dict], schema: dict, name: str) -> LLMResponse:
        return LLMResponse(
            content=self.outputs.pop(0),
            model=self.model,
            latency_s=0.5,
            prompt_tokens=1000,
            completion_tokens=300,
            reasoning_tokens=120,
            finish_reason="length",
            transport_retries=1,
            rate_limits=[{"status": "429"}, {"status": "200"}],
        )


def test_integrity_counts_retries_drops_labels_warnings_and_tokens() -> None:
    first = answer_json(
        ("Members get a blue card.", True, ["u1"]),
        ("Everyone gets a red car.", True, ["fabricated"]),
        ("It closes on Friday.", True, []),
        ("Fees are 5%.", False, []),
    )
    p = provisional(record(), answer(DetailedLLM(first, first)))
    i = p["integrity"]
    assert (i["attempts"], i["retried"], i["dropped"]) == (2, True, 2)
    assert i["dropped_by_rule"] == {"R1": 1, "R2": 1, "R3": 1}
    assert i["w1_warnings"] == 1  # "5%" in a non-factual sentence
    assert i["finish_reasons"] == ["length", "length"] and i["length_finishes"] == 2
    assert (i["transport_retries"], i["http_429"]) == (2, 2)
    assert (i["prompt_tokens"], i["completion_tokens"], i["reasoning_tokens"]) == (2000, 600, 240)
    labelled = answer_json(("PMAY-G: It lists three checks.", True, ["u1"]))
    rejected = provisional(record(), answer(FakeLLM(labelled, GOOD)))
    assert rejected["integrity"]["labels_rejected"] == 1
    both = answer_json(
        ("Members get a blue card.", True, ["u1"]), ("It lists three checks.", True, ["g1"])
    )
    added = provisional(record(), answer(FakeLLM(both), question="Tell me about PMAY"))
    assert added["integrity"]["labels_added"] == 2
