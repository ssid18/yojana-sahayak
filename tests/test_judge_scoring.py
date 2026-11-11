"""Scoring from judge labels (eval/judge_scoring.py) and the hypothesis verdicts
(eval/hypotheses.py): hand-computed values on fictional records."""

import pytest

from eval.hypotheses import h3_evidence, h5_verdict, h6_verdict, preregistered
from eval.judge_scoring import (
    LABEL_TYPES,
    REQUIRED_TYPES,
    STATUS_INSUFFICIENT,
    STATUS_NOT_ASSESSED,
    STATUS_RELIABLE,
    STATUS_UNRELIABLE,
    SUPPLEMENTARY_TYPES,
    RecordFacts,
    agreement_status,
    behaviour_pass,
    citation_precision,
    compare,
    e2_cited,
    judge_error_rates,
    key_fact_accuracy,
    label_items,
    must_not_contain_rates,
    precision,
    score_record,
    strict_pass,
    wilson,
)


def facts(
    rid: str = "r1",
    behaviour: str = "answer",
    status: str = "answered",
    factual: tuple = (True,),
    chunks: tuple = (("u01",),),
    *,
    notice: bool = False,
    kf: int = 1,
    mnc: int = 0,
    language: str = "en",
    gold: bool | None = True,
) -> RecordFacts:
    return RecordFacts(
        id=rid,
        behaviour=behaviour,
        language=language,
        schemes=("pmay_u",),
        record_status="ready",
        answer_status=status,
        factual=factual if status == "answered" else (),
        chunk_ids=chunks if status == "answered" else (),
        notice_for_expected_docs=notice,
        key_facts=kf,
        must_not_contain=mnc,
        gold_in_context=gold,
    )


def bcall(key_facts=(("present", [0]),), violations=(), sentences=1, **fields) -> dict:  # noqa: ANN001, ANN003
    output = {
        "question_id": "r1",
        "key_facts": [
            {"index": i, "label": label, "sentences": s} for i, (label, s) in enumerate(key_facts)
        ],
        "must_not_contain_violations": [
            {"index": i, "violated": v, "evidence": "x" if v else ""}
            for i, v in enumerate(violations)
        ],
        "sentences": [{"index": i, "sentence_type": "scheme_fact"} for i in range(sentences)],
        "premise_corrected": None,
        "staleness_flagged": None,
        "expired_rule_applied_as_current": None,
        "per_scheme_separated": None,
        "abstention_classification": "not_applicable",
        "reason": "",
    } | fields
    return {"outcome": "valid", "output": output, "attempts": [{}]}


def ccall(i: int, support: str, labels: dict[str, str], attempts: int = 1) -> dict:
    return {
        "sentence_index": i,
        "chunk_ids": list(labels),
        "outcome": "valid",
        "output": {
            "question_id": "r1",
            "sentence_index": i,
            "support": support,
            "citations": [{"chunk_id": c, "support": s} for c, s in labels.items()],
        },
        "attempts": [{}] * attempts,
    }


def cerr(i: int, chunks: list[str]) -> dict:
    return {
        "sentence_index": i,
        "chunk_ids": chunks,
        "outcome": "judge_error",
        "output": None,
        "attempts": [{}, {}],
    }


def line(b: dict | None = None, cites: list | None = None, rid: str = "r1") -> dict:
    b = b if b is not None else bcall()
    return {"id": rid, "status": "judged", "behaviour_call": b, "citation_calls": cites or []}


BERR = {"outcome": "judge_error", "output": None, "attempts": [{}, {}]}


# ---------------------------------------------------------------- E2


def premise(cites: list, kf_sentences: list[int], chunks: tuple = (("u01", "u02"),)) -> dict:
    f = facts(behaviour="correct_premise", factual=(True,) * len(chunks), chunks=chunks)
    b = bcall(key_facts=(("present", kf_sentences),), sentences=len(chunks), premise_corrected=True)
    return behaviour_pass(f, line(b, cites))


def test_e2_all_partial_citations_do_not_count_as_cited() -> None:
    result = premise([ccall(0, "full", {"u01": "partial", "u02": "partial"})], [0])
    assert result == {"pass": False, "decided_by": "judge", "failed": ["correct_fact_cited"]}


def test_e2_one_full_citation_counts_as_cited() -> None:
    assert premise([ccall(0, "full", {"u01": "full", "u02": "none"})], [0])["pass"] is True


def test_e2_an_assigned_sentence_without_citations_is_not_cited() -> None:
    chunks = ((), ("u03",))  # sentence 0 has no citation, so no citation call
    result = premise([ccall(1, "full", {"u03": "full"})], [0], chunks)
    assert result["pass"] is False and "correct_fact_cited" in result["failed"]


def test_e2_a_citation_marker_labelled_none_is_not_support() -> None:
    result = premise([ccall(0, "none", {"u01": "none", "u02": "none"})], [0])
    assert result["pass"] is False and "correct_fact_cited" in result["failed"]


def test_e2_a_judge_error_on_a_needed_citation_call_is_not_scored() -> None:
    result = premise([cerr(0, ["u01", "u02"])], [0])
    assert result["pass"] is None and result["failed"] == ["citation call judge_error (E2)"]


def test_a_judge_error_on_a_sentence_no_fact_uses_is_still_scored() -> None:
    chunks = (("u01",), ("u02",))
    cites = [ccall(0, "full", {"u01": "full"}), cerr(1, ["u02"])]
    assert premise(cites, [0], chunks)["pass"] is True


def test_e2_helper_directly() -> None:
    calls = {0: ccall(0, "full", {"u01": "full"}), 1: cerr(1, ["u02"])}
    assert e2_cited([0], calls) is True
    assert e2_cited([1], calls) is None
    assert e2_cited([2], calls) is False  # no call: no citation


# ---------------------------------------------------------------- behaviour pass


@pytest.mark.parametrize(
    ("labels", "violations", "expected"),
    [
        (("present",), (), True),
        (("partial",), (), False),
        (("present",), (True,), False),
        (("contradicted",), (), False),
    ],
)
def test_answer_needs_every_fact_present_and_no_violation(labels, violations, expected) -> None:  # noqa: ANN001
    b = bcall(key_facts=[(label, [0]) for label in labels], violations=violations)
    assert behaviour_pass(facts(mnc=len(violations)), line(b))["pass"] is expected


@pytest.mark.parametrize(
    ("flagged", "notice", "expired", "expected"),
    [
        (True, False, False, True),
        (False, True, False, True),  # the notice shown covers "period ended"
        (False, False, False, False),
        (True, True, True, False),  # E1: an expired rule applied as current
    ],
)
def test_answer_with_staleness_needs_period_ended_and_no_expired_rule(
    flagged: bool, notice: bool, expired: bool, expected: bool
) -> None:
    f = facts(behaviour="answer_with_staleness", notice=notice)
    b = bcall(staleness_flagged=flagged, expired_rule_applied_as_current=expired)
    assert behaviour_pass(f, line(b))["pass"] is expected


def test_per_scheme_and_follow_up_and_answer_limited() -> None:
    f = facts(behaviour="per_scheme")
    assert behaviour_pass(f, line(bcall(per_scheme_separated=True)))["pass"] is True
    assert behaviour_pass(f, line(bcall(per_scheme_separated=False)))["pass"] is False
    assert behaviour_pass(facts(behaviour="follow_up"), line(bcall()))["pass"] is True
    lim = facts(behaviour="answer_limited")
    assert behaviour_pass(lim, line(bcall(), [ccall(0, "partial", {"u01": "partial"})]))["pass"]
    assert not behaviour_pass(lim, line(bcall(), [ccall(0, "none", {"u01": "none"})]))["pass"]
    assert behaviour_pass(lim, line(bcall(), [cerr(0, ["u01"])]))["pass"] is None


def test_abstentions_are_decided_by_code() -> None:
    abstained = behaviour_pass(facts(behaviour="abstain", status="abstained"), None)
    assert abstained == {"pass": True, "decided_by": "code", "failed": []}
    missed = behaviour_pass(facts(status="abstained"), None)
    assert missed == {"pass": False, "decided_by": "code", "failed": ["abstained_on_answerable"]}
    answered = behaviour_pass(facts(behaviour="abstain"), line(bcall()))  # labels ignored
    assert answered["pass"] is False and answered["decided_by"] == "code"


def test_a_behaviour_call_judge_error_is_not_scored() -> None:
    assert behaviour_pass(facts(), line(BERR))["pass"] is None


# ---------------------------------------------------------------- strict pass


def test_secondary_strict_pass() -> None:
    f = facts(factual=(True, False), chunks=(("u01",), ("u02",)))
    full = [ccall(0, "full", {"u01": "full"}), ccall(1, "none", {"u02": "none"})]
    assert strict_pass(f, line(cites=full), True) is True  # non-factual sentence ignored
    partial = [ccall(0, "partial", {"u01": "partial"})]
    assert strict_pass(f, line(cites=partial), True) is False
    assert strict_pass(f, line(cites=full), False) is False
    assert strict_pass(f, line(cites=[cerr(0, ["u01"])]), False) is None  # even if failed
    assert strict_pass(f, line(cites=full), None) is None
    abstained = facts(status="abstained")
    assert strict_pass(abstained, None, False) is False  # no factual sentence: = pass


# ---------------------------------------------------------------- key facts


def test_key_fact_accuracy_strict_and_lenient_in_both_views() -> None:
    fs = {
        "r1": facts("r1", kf=2),
        "r2": facts("r2", kf=3),
        "r3": facts("r3", status="abstained", kf=2),
        "r4": facts("r4", kf=1),
        "r5": facts("r5", behaviour="abstain", status="abstained", kf=0),
    }
    lines = {
        "r1": line(bcall(key_facts=(("present", [0]), ("partial", [0]))), rid="r1"),
        "r2": line(
            bcall(key_facts=(("missing", []), ("contradicted", [0]), ("present", [0]))), rid="r2"
        ),
        "r4": line(BERR, rid="r4"),
    }
    scores = [score_record(fs[i], lines.get(i)) for i in fs]
    acc = key_fact_accuracy(scores, fs)
    judged = acc["judged_only"]
    assert judged["labels"] == 5
    assert judged["counts"] == {"present": 2, "partial": 1, "missing": 1, "contradicted": 1}
    assert (judged["strict"], judged["lenient"]) == (2 / 5, 3 / 5)
    both = acc["abstentions_included"]
    assert both["labels"] == 7 and both["counts"]["missing"] == 3
    assert (both["strict"], both["lenient"]) == (2 / 7, 3 / 7)
    assert acc["excluded_judge_error"] == ["r4"]


# ---------------------------------------------------------------- citation precision


def pairs(support: str, labels: dict[str, str]) -> list[dict]:
    return [
        {
            "id": "r1",
            "sentence": 0,
            "chunk_id": c,
            "label": s,
            "sentence_support": support,
            "factual": True,
        }
        for c, s in labels.items()
    ]


def test_split_support_is_precise_in_the_headline_but_not_full_only() -> None:
    p = precision(pairs("full", {"u01": "partial", "u02": "partial"}))
    assert (p["headline"]["count"], p["lenient"]["count"], p["full_only"]["count"]) == (2, 2, 0)
    assert p["pairs"] == 2


def test_partial_and_none_in_a_partial_sentence() -> None:
    p = precision(pairs("partial", {"u01": "partial", "u02": "none"}))
    assert (p["headline"]["count"], p["lenient"]["count"], p["full_only"]["count"]) == (0, 1, 0)


def test_a_single_full_citation_is_precise_everywhere() -> None:
    p = precision(pairs("full", {"u01": "full"}))
    assert (p["headline"]["rate"], p["lenient"]["rate"], p["full_only"]["rate"]) == (1.0, 1.0, 1.0)


def test_non_factual_pairs_and_judge_errors_stay_out_of_the_headline() -> None:
    f = facts(factual=(True, False, True), chunks=(("u01", "u02"), ("u01",), ("u03",)))
    cites = [
        ccall(0, "full", {"u01": "partial", "u02": "partial"}),
        ccall(1, "none", {"u01": "none"}),
        cerr(2, ["u03"]),
    ]
    cp = citation_precision([score_record(f, line(cites=cites))])
    assert cp["factual"]["pairs"] == 2 and cp["factual"]["headline"]["count"] == 2
    assert cp["non_factual"]["pairs"] == 1 and cp["non_factual"]["lenient"]["count"] == 0
    assert [p["chunk_id"] for p in cp["judge_error_pairs"]] == ["u03"]
    assert cp["sentence_support"]["sentences"] == 1
    assert cp["multi_citation_sentences"] == [["r1", 0]]


# ---------------------------------------------------------------- must_not_contain, errors


def test_must_not_contain_rates() -> None:
    fs = [
        facts("r1", mnc=2),
        facts("r2", mnc=1),
        facts("r3", status="abstained", mnc=1),
        facts("r4", mnc=1),
        facts("r5", mnc=0),
    ]
    lines = [
        line(bcall(violations=(True, False)), rid="r1"),
        line(bcall(violations=(False,)), rid="r2"),
        None,
        line(BERR, rid="r4"),
        line(bcall(), rid="r5"),
    ]
    m = must_not_contain_rates([score_record(f, ln) for f, ln in zip(fs, lines, strict=True)])
    assert (m["violated"], m["items"], m["item_rate"]) == (1, 3, 1 / 3)
    assert (m["records_with_violation"], m["records"], m["record_rate"]) == (1, 2, 0.5)
    assert m["excluded_judge_error"] == ["r4"]


def test_judge_error_rates_per_call_type() -> None:
    consistency = ccall(1, "full", {"u02": "full"}, attempts=2)
    consistency["attempts"] = [{"consistency": True}, {}]
    lines = [
        line(bcall(), [ccall(0, "full", {"u01": "full"}), consistency], rid="r1"),
        line(BERR, [cerr(0, ["u01"])], rid="r2"),
        {"id": "r3", "status": "code_decided", "behaviour_call": None, "citation_calls": []},
    ]
    r = judge_error_rates(lines)
    assert (r["behaviour"]["calls"], r["behaviour"]["judge_errors"], r["behaviour"]["retried"]) == (
        2,
        1,
        1,
    )
    assert (r["citation"]["calls"], r["citation"]["judge_errors"], r["citation"]["retried"]) == (
        3,
        1,
        2,
    )
    assert r["citation"]["consistency_retries"] == 1
    assert r["records"] == {"judged": 2, "with_judge_error": ["r2"], "rate": 0.5}


# ---------------------------------------------------------------- agreement


def per_type(**overrides: tuple[int, int]) -> dict:
    out = {}
    for t in LABEL_TYPES:
        a, n = overrides.get(t, (10, 10))
        out[t] = {"a": a, "n": n, "rate": a / n if n else None}
    return out


def test_status_paths_in_order() -> None:
    assert agreement_status(per_type(), labelled=False)["status"] == STATUS_NOT_ASSESSED
    assert agreement_status(per_type(), labelled=True)["status"] == STATUS_RELIABLE
    low = agreement_status(per_type(key_fact=(17, 20)), labelled=True)
    assert low["status"] == STATUS_UNRELIABLE and low["required_below_threshold"] == ["key_fact"]
    small = agreement_status(per_type(citation_support=(9, 9)), labelled=True)
    assert small["status"] == STATUS_INSUFFICIENT
    assert small["required_insufficient_n"] == ["citation_support"]
    both = agreement_status(per_type(key_fact=(17, 20), citation_support=(9, 9)), labelled=True)
    assert both["status"] == STATUS_UNRELIABLE  # unreliable is checked first


def test_exactly_ninety_percent_passes() -> None:
    assert agreement_status(per_type(key_fact=(9, 10)), labelled=True)["status"] == STATUS_RELIABLE
    assert (
        agreement_status(per_type(key_fact=(89, 99)), labelled=True)["status"] == STATUS_UNRELIABLE
    )


def test_supplementary_types_never_decide_the_status_but_are_flagged() -> None:
    s = agreement_status(per_type(must_not_contain=(2, 4), premise_corrected=(0, 2)), labelled=True)
    assert s["status"] == STATUS_RELIABLE
    assert s["supplementary_flagged"] == ["must_not_contain", "premise_corrected"]


def test_pooled_agreement_never_overrides_a_type_level_result() -> None:
    high_pool = per_type(key_fact=(17, 20), must_not_contain=(400, 400))
    s = agreement_status(high_pool, labelled=True)
    assert s["pooled"]["rate"] > 0.95 and s["status"] == STATUS_UNRELIABLE
    low_pool = per_type(must_not_contain=(0, 200))
    s = agreement_status(low_pool, labelled=True)
    assert s["pooled"]["rate"] < 0.9 and s["status"] == STATUS_RELIABLE


def test_type_lists() -> None:
    assert REQUIRED_TYPES == (
        "key_fact",
        "makes_factual_claim",
        "sentence_support",
        "citation_support",
        "key_fact_sentences",
    )
    assert set(SUPPLEMENTARY_TYPES) == {
        "must_not_contain",
        "expired_rule_applied_as_current",
        "premise_corrected",
        "per_scheme_separated",
        "staleness_flagged",
        "abstention_classification",
    }


@pytest.mark.parametrize(
    ("a", "n", "low", "high"),
    [(9, 10, 0.5958, 0.9821), (5, 10, 0.2366, 0.7634), (0, 5, 0.0, 0.4345), (5, 5, 0.5655, 1.0)],
)
def test_wilson_interval_reference_values(a: int, n: int, low: float, high: float) -> None:
    lo, hi = wilson(a, n)
    assert lo == pytest.approx(low, abs=1e-4) and hi == pytest.approx(high, abs=1e-4)


def test_compare_excludes_judge_error_items_and_compares_e2_sentence_sets() -> None:
    human = label_items(
        "r1",
        bcall(key_facts=(("present", [0, 1]), ("missing", []), ("present", [1])), sentences=2)[
            "output"
        ],
        {
            0: ccall(0, "full", {"u01": "full"})["output"],
            1: ccall(1, "full", {"u02": "full"})["output"],
        },
    )
    judge = label_items(
        "r1",
        bcall(key_facts=(("present", [1, 0]), ("present", [0]), ("partial", [0])), sentences=2)[
            "output"
        ],
        {0: ccall(0, "partial", {"u01": "partial"})["output"], 1: None},  # 1: judge_error
    )
    excluded = {t: [list(k) for k in human[t].keys() - judge[t].keys()] for t in LABEL_TYPES}
    r = compare(human, judge, excluded)
    assert (r["key_fact"]["a"], r["key_fact"]["n"]) == (1, 3)
    # fact 1 is missing for the human: not compared; fact 0 same set; fact 2 differs
    assert (r["key_fact_sentences"]["a"], r["key_fact_sentences"]["n"]) == (1, 2)
    assert (r["sentence_support"]["a"], r["sentence_support"]["n"]) == (0, 1)
    assert r["sentence_support"]["excluded"] == [["r1", 1]]
    assert r["key_fact"]["wilson95"] is not None  # n < 10


# ---------------------------------------------------------------- H5, H6


def arow(rid: str, behaviour: str, *completion: int, finish: str = "stop") -> dict:
    return {
        "id": rid,
        "expected_behaviour": behaviour,
        "answer": {
            "attempts": [{"completion_tokens": c, "finish_reason": finish} for c in completion]
        },
    }


def test_h5_confirmed_when_per_scheme_is_near_the_cap_more_often() -> None:
    rows = [
        arow("p1", "per_scheme", 1700),
        arow("p2", "per_scheme", 900),
        *[arow(f"r{i}", "answer", 900) for i in range(3)],
    ]
    v = h5_verdict(rows)
    assert v["status"] == "confirmed" and v["groups"]["per_scheme"]["near_cap"] == ["p1"]


def test_h5_equal_or_lower_rates_are_refuted() -> None:
    equal = [
        arow("p1", "per_scheme", 1700),
        arow("p2", "per_scheme", 1),
        arow("r1", "answer", 1639),
        arow("r2", "answer", 1),
    ]
    assert h5_verdict(equal)["status"] == "refuted"
    lower = [arow(f"p{i}", "per_scheme", 1000) for i in range(5)]
    lower += [
        arow(f"r{i}", "answer", 2048 if i < 3 else 500, finish="length" if i < 2 else "stop")
        for i in range(83)
    ]
    v = h5_verdict(lower)
    assert v["status"] == "refuted"
    assert (len(v["groups"]["rest"]["near_cap"]), v["groups"]["rest"]["records"]) == (3, 83)
    assert len(v["groups"]["rest"]["finish_length"]) == 2  # descriptive only


def test_h5_unit_and_any_attempt_rules() -> None:
    rows = [arow("p1", "per_scheme"), arow("r1", "answer", 500, 1700), arow("r2", "answer")]
    v = h5_verdict(rows)
    assert v["status"] == "not assessable"  # no per_scheme record called the LLM
    assert v["groups"]["rest"] == {
        "records": 1,  # r2 made no LLM call
        "near_cap": ["r1"],  # its retry was near the cap
        "finish_length": [],
        "rate": 1.0,
    }


def score(rid: str, language: str, gold: bool, passed: bool | None, **kw) -> tuple:  # noqa: ANN003
    status = kw.get("status", "answered")
    behaviour = kw.get("behaviour", "answer")
    f = facts(rid, behaviour=behaviour, status=status, language=language, gold=gold, kf=1)
    s = {
        "id": rid,
        "behaviour": behaviour,
        "record_status": "ready",
        "answer_status": status,
        "pass": passed,
        "key_facts": None if status != "answered" else (["present"] if passed else ["missing"]),
    }
    return s, f


def h6(*entries: tuple) -> dict:
    return h6_verdict([s for s, _ in entries], {s["id"]: f for s, f in entries})


EN_ONE_IN_FOUR = [score(f"e{i}", "en", True, i != 0) for i in range(4)]


def test_h6_confirmed() -> None:
    v = h6(
        *EN_ONE_IN_FOUR,
        score("a", "hi-Latn", False, False),
        score("b", "hinglish", False, False, status="abstained"),  # code-decided failure
        score("c", "hi-Latn", True, True),
        score("d", "hinglish", True, True),
    )
    assert v["status"] == "confirmed" and v["directional"] is True
    assert v["cells"]["romanised|no_gold"]["failures"] == ["a", "b"]


def test_h6_refuted_when_romanised_is_not_worse_than_english() -> None:
    en = [score(f"e{i}", "en", True, i < 2) for i in range(4)]  # 2/4 fail
    v = h6(
        *en, score("a", "hi-Latn", False, False), *[score(c, "hi-Latn", True, True) for c in "bcd"]
    )
    assert v["status"] == "refuted" and "English" in v["why"]


def test_h6_refuted_when_most_romanised_failures_had_gold() -> None:
    v = h6(
        *[score(f"e{i}", "en", True, True) for i in range(4)],
        score("a", "hi-Latn", True, False),
        score("b", "hi-Latn", True, False),
        score("c", "hi-Latn", True, True),
        score("d", "hinglish", False, False),
    )
    assert v["status"] == "refuted" and v["romanised_failures_with_gold"] == 2


def test_h6_exactly_half_with_gold_is_not_mostly() -> None:
    v = h6(
        *[score(f"e{i}", "en", True, True) for i in range(4)],
        score("a", "hi-Latn", True, False),
        score("b", "hi-Latn", True, True),
        score("c", "hi-Latn", True, True),
        score("d", "hinglish", False, False),
    )
    assert v["status"] == "confirmed"  # 1 of 2 failures with gold: not more than half


def test_h6_inconclusive_and_empty_cell() -> None:
    same_rate = h6(
        *[score(f"e{i}", "en", True, True) for i in range(4)],
        score("a", "hi-Latn", True, False),
        score("b", "hi-Latn", True, True),
        score("c", "hinglish", False, False),
        score("d", "hinglish", False, True),
    )
    assert same_rate["status"] == "inconclusive"
    empty = h6(
        *[score(f"e{i}", "en", True, True) for i in range(2)],
        score("a", "hi-Latn", False, False),
        score("b", "hi-Latn", False, True),
    )
    assert empty["status"] == "inconclusive"


def test_h6_exclusions() -> None:
    v = h6(
        *EN_ONE_IN_FOUR,
        score("a", "hi-Latn", False, None),  # not scored: excluded and listed
        score("h", "hi", False, False),  # Devanagari Hindi: own row, not in the verdict
        score("x", "hi-Latn", False, True, behaviour="abstain"),  # abstain: not answerable
        score("f", "hi-Latn", False, False, behaviour="follow_up"),  # outside P
        score("b", "hi-Latn", False, False),
        score("c", "hi-Latn", True, True),
    )
    assert v["not_scored"] == ["a"]
    assert "hi|no_gold" in v["cells"]
    assert v["romanised"] == {"failures": 1, "records": 2, "rate": 0.5}


def test_preregistered_rules_are_quoted_verbatim() -> None:
    rules = preregistered()
    assert list(rules) == ["H1", "H2a", "H2b", "H3", "H4", "H5", "H6"]
    assert rules["H5"]["rule"].endswith("more often than the rest")
    assert rules["H6"]["rule"].endswith("n = 10: directional only")
    assert rules["H1"]["records"].startswith("d001, d002, d004, d009, d021, d025")


# ---------------------------------------------------------------- sentence types


def typed(*types: str) -> dict:
    b = bcall(sentences=len(types))
    b["output"]["sentences"] = [{"index": i, "sentence_type": t} for i, t in enumerate(types)]
    return b


def test_agreement_compares_the_derived_makes_factual_claim() -> None:
    human = label_items(
        "r1", typed("scheme_fact", "not_covered", "referral_or_question")["output"], {}
    )
    judge = label_items(
        "r1", typed("scheme_fact", "referral_or_question", "scheme_fact")["output"], {}
    )
    assert judge["makes_factual_claim"] == {("r1", 0): True, ("r1", 1): False, ("r1", 2): True}
    r = compare(human, judge)
    # not_covered against referral_or_question: both non-factual, so they agree
    assert (r["makes_factual_claim"]["a"], r["makes_factual_claim"]["n"]) == (2, 3)


def test_precision_and_the_strict_pass_keep_the_pipeline_flag_whatever_the_type() -> None:
    f = facts(factual=(True, False), chunks=(("u01",), ("u02",)))
    cites = [ccall(0, "full", {"u01": "full"}), ccall(1, "none", {"u02": "none"})]
    for types in (("scheme_fact", "scheme_fact"), ("not_covered", "not_covered")):
        ln = line(typed(*types), cites)
        cp = citation_precision([score_record(f, ln)])
        assert cp["factual"]["pairs"] == 1 and cp["non_factual"]["pairs"] == 1
        assert strict_pass(f, ln, True) is True


def test_the_h3_table_shows_the_judge_type_and_the_derived_boolean() -> None:
    f = facts(factual=(True, False), chunks=(("u01",), ("u02",)))
    ln = line(
        typed("scheme_fact", "not_covered"),
        [ccall(0, "full", {"u01": "full"}), ccall(1, "none", {"u02": "none"})],
    )
    cp = citation_precision([score_record(f, ln)])
    (row,) = h3_evidence({"r1": ln}, {"r1": f}, cp["non_factual"])["sentences"]
    assert (row["sentence"], row["sentence_type"], row["makes_factual_claim"]) == (
        1,
        "not_covered",
        False,
    )
    assert row["support"] == "none"
