"""Retrieval metrics (eval/SCORING.md §4): hand-computed values on fictional chunk ids."""

import pytest

from eval.metrics import (
    MRR_K,
    RECALL_K,
    evidence_complete,
    exclusion,
    gold_in_context,
    gold_ranks,
    metric_block,
    recall_at_k,
    reciprocal_rank,
    record_metrics,
    summarize_retrieval,
)

RANKED = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11"]


def test_k_values_follow_the_spec() -> None:
    assert (RECALL_K, MRR_K) == (5, 10)


@pytest.mark.parametrize(
    ("gold", "mode", "expected"),
    [
        (["c3"], "any", 1.0),
        (["c6"], "any", 0.0),  # rank 6 is outside the top 5
        (["c9", "c2"], "any", 1.0),  # any one gold chunk is enough
        (["c2", "c4"], "all", 1.0),
        (["c2", "c7"], "all", 0.5),
        (["c2", "c4", "c6", "x"], "all", 0.5),
        (["x", "y"], "all", 0.0),
    ],
)
def test_recall_at_5(gold: list[str], mode: str, expected: float) -> None:
    assert recall_at_k(RANKED, gold, mode) == expected


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        (["c1"], 1.0),
        (["c4"], 0.25),
        (["c9", "c3"], 1 / 3),  # first gold chunk found, whatever the order of the labels
        (["c10"], 0.1),
        (["c11"], 0.0),  # rank 11 is outside the top 10
        (["x"], 0.0),
    ],
)
def test_reciprocal_rank_at_10(gold: list[str], expected: float) -> None:
    assert reciprocal_rank(RANKED, gold) == pytest.approx(expected)


def test_short_lists_count_missing_ranks_as_misses() -> None:
    short = ["c1", "c2", "c3", "c4", "c5", "c6"]  # e.g. two schemes x 3 per scheme
    assert reciprocal_rank(short, ["c7"]) == 0.0
    assert recall_at_k(short[:3], ["c4"], "any") == 0.0
    m = record_metrics(short, short, ["c6"], "any")
    assert m["list_length"] == 6 and m["rr_at_10"] == pytest.approx(1 / 6)


def test_gold_in_context_and_evidence_completeness() -> None:
    context = ["c1", "c2", "c3"]
    assert gold_in_context(context, ["c3", "c9"]) and not gold_in_context(context, ["c9"])
    assert evidence_complete(context, ["c1", "c3"]) and not evidence_complete(context, ["c1", "c9"])


def test_record_metrics_for_both_gold_modes() -> None:
    context = RANKED[:8]
    any_mode = record_metrics(RANKED, context, ["c9", "c4"], "any")
    assert any_mode == {
        "recall_at_5": 1.0,
        "rr_at_10": 0.25,
        "gold_in_context": True,
        "evidence_complete": None,  # only defined for gold_mode all
        "first_gold_rank": 4,
        "gold_ranks": {"c9": 9, "c4": 4},
        "list_length": 11,
        "context_length": 8,
    }
    all_mode = record_metrics(RANKED, context, ["c2", "c9"], "all")
    assert all_mode["recall_at_5"] == 0.5 and all_mode["evidence_complete"] is False
    assert gold_ranks(RANKED, ["x"]) == {"x": None}


def test_metrics_need_gold_and_a_known_mode() -> None:
    with pytest.raises(ValueError, match="at least one gold chunk"):
        recall_at_k(RANKED, [], "any")
    with pytest.raises(ValueError, match="gold_mode"):
        recall_at_k(RANKED, ["c1"], "some")


@pytest.mark.parametrize(
    ("behaviour", "status", "gold", "expected"),
    [
        ("answer", "ready", ["c1"], None),
        ("per_scheme", "ready", ["c1", "c2"], None),
        ("answer", "draft", ["c1"], "draft"),
        ("answer", "ready", [], "unlabelled"),
        ("answer", "draft", [], "unlabelled"),
        ("abstain", "ready", [], "no_gold_by_design"),
        ("follow_up", "ready", [], "no_gold_by_design"),
    ],
)
def test_exclusion(behaviour: str, status: str, gold: list[str], expected: str | None) -> None:
    assert exclusion(behaviour, status, gold) == expected


def row(rid: str, gold: list[str], mode: str | None, **kw) -> dict:  # noqa: ANN003
    behaviour = kw.pop("expected_behaviour", "answer")
    status = kw.pop("record_status", "ready")
    ranked = kw.pop("ranked", RANKED)
    context = kw.pop("context", RANKED[:8])
    return {
        "id": rid,
        "record_status": status,
        "expected_behaviour": behaviour,
        "language": kw.pop("language", "en"),
        "expected_schemes": kw.pop("expected_schemes", ["pmay_u"]),
        "categories": kw.pop("categories", ["single_fact"]),
        "gold_mode": mode,
        "excluded": exclusion(behaviour, status, gold),
        "metrics": record_metrics(ranked, context, gold, mode) if gold else None,
    }


ROWS = [
    row("d001", ["c1"], "any"),  # R@5 1, RR 1, in context
    row("d002", ["c6"], "any", language="hi", expected_schemes=["pm_kisan"]),  # 0, 1/6, in ctx
    row("d003", ["c2", "c9"], "all", expected_schemes=["pmay_u", "pmay_g"]),  # 0.5, 1/2, incomplete
    row("d004", ["c1", "c3"], "all", expected_behaviour="per_scheme"),  # 1, 1, complete
    row("d005", ["c11"], "any", ranked=RANKED[:6], context=RANKED[:6]),  # 0, 0, not in ctx
    row("d006", ["c1"], "any", record_status="draft"),
    row("d007", [], None, expected_behaviour="abstain", expected_schemes=[]),
    row("d008", [], None, expected_behaviour="follow_up"),
]


def test_metric_block_means_over_records() -> None:
    block = metric_block(ROWS[:5])
    assert block["n"] == 5
    assert block["recall_at_5"] == pytest.approx((1 + 0 + 0.5 + 1 + 0) / 5)
    assert block["mrr_at_10"] == pytest.approx((1 + 1 / 6 + 1 / 2 + 1 + 0) / 5)
    assert block["gold_in_context"] == pytest.approx(4 / 5)
    assert block["evidence_complete"] == {"n": 2, "value": 0.5}
    empty = metric_block([])
    assert empty["n"] == 0 and empty["recall_at_5"] is None
    assert empty["evidence_complete"] == {"n": 0, "value": None}


def test_summary_uses_ready_labelled_records_and_lists_the_rest() -> None:
    s = summarize_retrieval(ROWS)
    assert s["headline"]["n"] == 5
    assert s["drafts"]["n"] == 1 and s["drafts"]["recall_at_5"] == 1.0
    assert s["excluded"] == {
        "no_gold_by_design": ["d007", "d008"],
        "unlabelled": [],
        "draft": ["d006"],
    }
    assert set(s["by_gold_mode"]) == {"any", "all"} and s["by_gold_mode"]["all"]["n"] == 2
    # a multi-scheme record counts once under each of its schemes
    assert {k: v["n"] for k, v in s["by_scheme"].items()} == {
        "pm_kisan": 1,
        "pmay_g": 1,
        "pmay_u": 4,
    }
    assert {k: v["n"] for k, v in s["by_language"].items()} == {"en": 4, "hi": 1}
    assert {k: v["n"] for k, v in s["by_behaviour"].items()} == {"answer": 4, "per_scheme": 1}
    assert s["by_scheme"]["pm_kisan"]["mrr_at_10"] == pytest.approx(1 / 6)
    assert s["list_lengths"] == {"11": 4, "6": 1} and s["short_lists"] == 1
    assert s["context_lengths"] == {"8": 4, "6": 1}


def test_summary_of_nothing_is_empty_not_an_error() -> None:
    s = summarize_retrieval([row("d007", [], None, expected_behaviour="abstain")])
    assert s["headline"]["n"] == 0 and s["headline"]["mrr_at_10"] is None
    assert s["by_scheme"] == {} and s["list_lengths"] == {} and s["short_lists"] == 0
