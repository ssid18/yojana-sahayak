"""Retrieval metrics (eval/SCORING.md §4): hand-computed values on fictional chunk ids."""

import pytest

from eval.metrics import (
    MRR_K,
    RECALL_K,
    abstention_metrics,
    evidence_complete,
    exclusion,
    follow_up_section,
    gold_in_context,
    gold_ranks,
    metric_block,
    operational,
    operational_all_attempts,
    percentile,
    recall_at_k,
    reciprocal_rank,
    record_metrics,
    summarize_answers,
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


# ---------------------------------------------------------------- answers (full mode)


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([], 50, None),
        ([7.0], 95, 7.0),
        (list(range(1, 11)), 50, 5),
        (list(range(1, 11)), 95, 10),
        (list(range(1, 21)), 95, 19),
        ([30, 10, 20], 50, 20),  # input order does not matter
    ],
)
def test_nearest_rank_percentile(values: list[float], q: float, expected: float | None) -> None:
    assert percentile(values, q) == expected


CLASS = {"answered": "non_abstention", "abstained": "abstention", "error": "excluded_error"}


def arow(rid: str, behaviour: str = "answer", status: str = "answered", **kw) -> dict:  # noqa: ANN003
    """A full-mode result row with only the fields the answer metrics read."""
    integrity = {
        "llm_called": True,
        "attempts": 1,
        "retried": False,
        "unparseable_attempts": 0,
        "dropped": 0,
        "dropped_by_rule": {},
        "labels_added": 0,
        "labels_rejected": 0,
        "w1_warnings": 0,
        "finish_reasons": ["stop"],
        "length_finishes": 0,
        "transport_retries": 0,
        "http_429": 0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "reasoning_tokens": 5,
    } | kw.pop("integrity", {})
    return {
        "id": rid,
        "record_status": kw.pop("record_status", "ready"),
        "expected_behaviour": behaviour,
        "language": kw.pop("language", "en"),
        "expected_schemes": kw.pop("expected_schemes", ["pmay_u"]),
        "status": status,
        "answer": {"abstain_source": kw.pop("source", "model" if status == "abstained" else None)},
        "provisional": {
            "abstention": {"classification": kw.pop("classification", CLASS[status])},
            "staleness": {"notices_shown": kw.pop("notices", [])},
            "must_not_contain": [
                {"item": item, "literal_match": True} for item in kw.pop("literal", [])
            ],
            "integrity": integrity,
            "blocking": kw.pop("blocking", []),
            "judge_required": kw.pop("judge", []),
        },
        "pacing": kw.pop(
            "pacing",
            {
                "calls": [{"estimated_prompt_tokens": 120, "prompt_tokens": 100}],
                "requests": 1,
                "wait_s": 0.0,
            },
        ),
        "timings_ms": kw.pop(
            "timings", {"retrieval": 50.0, "llm": 950.0, "total": 1000.0, "wall": 1000.0}
        ),
    }


ABSTENTION_ROWS = [
    arow("a1", "abstain", "abstained"),  # true positive
    arow("a2", "abstain", "answered", blocking=["answered_on_abstain_record"]),  # false negative
    arow("a3", "abstain", "error"),  # error: outside the population
    arow("r1", "answer", "answered"),  # true negative
    arow("r2", "answer", "abstained", blocking=["abstained_on_answerable"]),  # false positive
    arow("r3", "correct_premise", "answered"),  # true negative
    arow("r4", "answer", "answered", classification="needs_judge"),  # waits for the judge
    arow("f1", "follow_up", "abstained", blocking=["abstained_on_follow_up"]),  # own section
    arow("x1", "abstain", "abstained", record_status="draft"),  # drafts are not counted
]


def test_abstention_precision_and_recall_follow_the_spec_population() -> None:
    m = abstention_metrics(ABSTENTION_ROWS)
    assert (m["population"], m["decided"]) == (6, 5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["answered_on_abstain"] == ["a2"] and m["abstained_on_answerable"] == ["r2"]
    assert m["pending_judge"] == ["r4"]
    assert m["by_behaviour"] == {
        "abstain": {"n": 2, "abstained": 1, "pending_judge": 0},
        "answer": {"n": 3, "abstained": 1, "pending_judge": 1},
        "correct_premise": {"n": 1, "abstained": 0, "pending_judge": 0},
    }
    empty = abstention_metrics([arow("r1")])
    assert empty["precision"] is None and empty["recall"] is None


def test_follow_up_is_reported_on_its_own() -> None:
    rows = [
        arow("f1", "follow_up", "abstained"),
        arow("f2", "follow_up", "answered"),
        arow("f3", "follow_up", "error"),
        arow("f4", "follow_up", "abstained", record_status="draft"),
    ]
    assert follow_up_section(rows) == {
        "n": 3,
        "abstained": ["f1"],
        "answered": ["f2"],
        "error": ["f3"],
        "abstention_rate": 0.5,
    }


def test_answer_summary_groups_ready_records_and_lists_findings() -> None:
    rows = [
        arow("d1", literal=["two-wheeler"], notices=["doc_urban"], judge=["key_facts"]),
        arow(
            "d2",
            "per_scheme",
            expected_schemes=["pmay_g", "pmay_u"],
            language="hi",
            judge=["citation_support", "key_facts"],
        ),
        arow("d3", "answer", "abstained", source="no_chunks", blocking=["abstained_on_answerable"]),
        arow("d4", "answer", "error"),
        arow("d5", record_status="draft"),
    ]
    s = summarize_answers(rows)
    assert s["overall"] == {
        "n": 4,
        "answered": 2,
        "abstained": 1,
        "error": 1,
        "abstained_by_source": {"no_chunks": 1},
        "blocking": {"abstained_on_answerable": 1},
        "must_not_contain_literal": 1,
        "notices_shown": 1,
    }
    assert {k: v["n"] for k, v in s["by_scheme"].items()} == {"pmay_g": 1, "pmay_u": 4}
    assert {k: v["n"] for k, v in s["by_language"].items()} == {"en": 3, "hi": 1}
    assert {k: v["n"] for k, v in s["by_behaviour"].items()} == {"answer": 3, "per_scheme": 1}
    assert s["drafts"]["n"] == 1 and s["drafts"]["answered"] == 1
    assert s["blocking"] == {"abstained_on_answerable": ["d3"]}
    assert s["must_not_contain_literal"] == [{"id": "d1", "items": ["two-wheeler"]}]
    assert s["errors"] == ["d4"]
    assert s["pending_judge"] == {"records": 2, "criteria": {"citation_support": 1, "key_facts": 2}}


def test_operational_latency_leaves_out_waits_errors_and_records_without_the_llm() -> None:
    no_llm = {"llm_called": False, "attempts": 0, "prompt_tokens": 0, "finish_reasons": []}
    rows = [
        arow("d1", timings={"retrieval": 40.0, "llm": 760.0, "total": 800.0, "wall": 30800.0}),
        arow(
            "d2",
            integrity={
                "attempts": 2,
                "retried": True,
                "dropped": 1,
                "dropped_by_rule": {"R3": 1},
                "length_finishes": 1,
                "transport_retries": 1,
                "http_429": 1,
                "w1_warnings": 2,
                "labels_added": 1,
                "prompt_tokens": 300,
            },
            pacing={
                "calls": [
                    {
                        "estimated_prompt_tokens": 160,
                        "prompt_tokens": 150,
                        "http_statuses": ["429", "200"],  # a 429, then success
                        "transport_retries": 1,
                    },
                    {"estimated_prompt_tokens": 160, "prompt_tokens": 150},
                ],
                "requests": 3,
                "wait_s": 30.0,
            },
            timings={"retrieval": 60.0, "llm": 1940.0, "total": 2000.0, "wall": 2000.0},
        ),
        arow("d3", "abstain", "abstained", source="not_indexed", integrity=no_llm),
        arow(
            "d4",
            status="error",
            pacing={
                "calls": [
                    {
                        "estimated_prompt_tokens": 100,
                        "prompt_tokens": None,
                        "http_statuses": ["429", "429", "429", "429"],  # the call that failed
                        "transport_retries": 3,
                    }
                ],
                "requests": 4,
                "wait_s": 0.0,
            },
            timings={"retrieval": 50.0, "llm": 0.0, "total": 60.0, "wall": 9000.0},
        ),
    ]
    for r in rows[2:3]:
        r["pacing"] = {"calls": [], "requests": 0, "wait_s": 0.0}
        r["timings_ms"] = {"retrieval": 5.0, "llm": 0.0, "total": 5.0, "wall": 5.0}
    op = operational(rows)
    assert op["records"] == 4 and op["llm_records"] == 3
    assert op["latency_ms"] == {"n": 2, "p50": 800.0, "p95": 2000.0}  # d1 and d2 only
    assert op["wall_s"] == 41.8 and op["pacing_wait_s"] == 30.0 and op["requests"] == 8
    # provider-counted, failed calls included: 1 + 4 HTTP 429s, 1 + 3 transport retries
    assert (op["llm_calls"], op["answer_retries"], op["transport_retries"]) == (4, 1, 4)
    assert op["http_429"] == 5 and op["dropped"] == {"sentences": 1, "by_rule": {"R3": 1}}
    assert op["w1_warnings"] == {"total": 2, "records": 1}
    assert op["labels"] == {"added": 1, "rejected": 0}
    assert op["finish_length"] == {
        "calls": 4,
        "length": 1,
        "per_call": 0.25,
        "records": 3,
        "records_with_length": 1,
        "per_record": pytest.approx(1 / 3),
    }
    assert op["tokens"]["prompt"] == {"total": 500, "mean": pytest.approx(500 / 3), "p95": 300}
    assert op["prompt_estimate"] == {
        "calls": 3,  # d4's failed call has no real count
        "mean_estimated": pytest.approx(440 / 3),
        "mean_actual": pytest.approx(400 / 3),
    }
    assert op["near_cap"] == {"threshold_tokens": None, "records": 0, "ids": []}  # no limit given


def paced(*calls: dict, wait_s: float = 0.0) -> dict:
    """A result row's pacing block from per-call usage."""
    full = [
        {
            "estimated_prompt_tokens": 120,
            "prompt_tokens": None,
            "completion_tokens": None,
            "http_statuses": ["200"],
        }
        | c
        for c in calls
    ]
    return {"calls": full, "requests": len(full), "wait_s": wait_s}


def usage(calls: int, prompt: int, completion: int, http_429: int, wait_s: float) -> dict:
    """One run.json segment's usage record."""
    return {
        "calls": calls,
        "requests": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "http_429": http_429,
        "transport_retries": 0,
        "pacing_wait_s": wait_s,
    }


def resumed_lines() -> tuple[list[dict], list[dict]]:
    """d2 hit a daily-limit 429 in segment 1 and was answered on resume (segment 2)."""
    lines = [
        arow("d1", pacing=paced({"prompt_tokens": 100, "completion_tokens": 20}, wait_s=1.0)),
        arow(
            "d2",
            status="error",
            integrity={"llm_called": False, "attempts": 0},
            pacing=paced({"http_statuses": ["429"]}, wait_s=40.17),
        ),
        arow("d2", pacing=paced({"prompt_tokens": 110, "completion_tokens": 30})),
    ]
    segments = [
        {"number": 1, "usage": usage(2, 100, 20, 1, 41.17)},
        {"number": 2, "usage": usage(1, 110, 30, 0, 0.0)},
    ]
    return lines, segments


def test_the_all_attempts_view_counts_a_superseded_daily_limit_line() -> None:
    lines, segments = resumed_lines()
    latest = operational([lines[0], lines[2]])
    assert (latest["requests"], latest["http_429"]) == (2, 0)  # unchanged: latest lines only

    every = operational_all_attempts(lines, segments)
    assert every["lines"] == 3
    assert every["superseded"] == [{"line": 2, "id": "d2", "status": "error"}]
    assert every["totals"] == {
        "calls": 3,
        "requests": 3,
        "prompt_tokens": 210,  # the failed call counts 0 tokens
        "completion_tokens": 50,
        "http_429": 1,
        "transport_retries": 0,
        "pacing_wait_s": 41.17,
    }
    check = every["segments"]
    assert check["compared"] and check["all_match"] and check["segments"] == 2
    assert all(check["matches"].values())


def test_a_difference_from_the_segment_usage_is_reported_per_field() -> None:
    lines, segments = resumed_lines()
    segments[1]["usage"]["prompt_tokens"] = 999
    check = operational_all_attempts(lines, segments)["segments"]
    assert check["compared"] and not check["all_match"]
    assert [f for f, ok in check["matches"].items() if not ok] == ["prompt_tokens"]
    assert check["sums"]["prompt_tokens"] == 1099


def test_pacing_waits_match_within_the_rounding_tolerance_only() -> None:
    lines, segments = resumed_lines()  # 3 calls + 2 segments: 0.005 * 5 = 0.025 s
    segments[0]["usage"]["pacing_wait_s"] = 41.19  # 0.02 s off: within the bound
    check = operational_all_attempts(lines, segments)["segments"]
    assert check["pacing_wait_tolerance_s"] == 0.025 and check["all_match"]
    segments[0]["usage"]["pacing_wait_s"] = 41.20  # 0.03 s off: outside it
    assert not operational_all_attempts(lines, segments)["segments"]["all_match"]
    segments[0]["usage"]["pacing_wait_s"] = 41.25
    check = operational_all_attempts(lines, segments)["segments"]
    assert not check["matches"]["pacing_wait_s"] and not check["all_match"]


def test_the_wait_tolerance_bounds_the_rounding_difference() -> None:
    """Rounded per call (lines) against rounded once per segment (run.json), as the pacer
    and runner record them: the difference never exceeds 0.005 s x (calls + segments)."""
    import random

    from eval.metrics import wait_tolerance_s

    rng = random.Random(20261109)
    worst = 0.0
    for _ in range(2000):
        segments = []
        line_total = 0.0
        calls = 0
        for _segment in range(rng.randint(1, 4)):
            waits = [rng.uniform(0, 90) * rng.choice((0, 1)) for _ in range(rng.randint(0, 40))]
            calls += len(waits)
            per_line = [
                round(sum(round(w, 2) for w in waits[i : i + 3]), 2)
                for i in range(0, len(waits), 3)
            ]
            line_total += sum(per_line)
            segments.append({"usage": {"pacing_wait_s": round(sum(waits), 2)}})
        lines = round(line_total, 2)
        segs = round(sum(seg["usage"]["pacing_wait_s"] for seg in segments), 2)
        bound = wait_tolerance_s(calls, segments)
        worst = max(worst, abs(lines - segs) / bound if bound else 0.0)
        assert abs(lines - segs) <= bound + 1e-9
    assert worst > 0.3  # the bound is not loose by orders of magnitude


def test_segments_without_usage_are_not_compared() -> None:
    lines, segments = resumed_lines()
    assert operational_all_attempts(lines, None)["segments"] == {
        "segments": 0,
        "compared": False,
        "reason": "no segments recorded",
    }
    segments[1]["usage"] = None
    assert operational_all_attempts(lines, segments)["segments"] == {
        "segments": 2,
        "compared": False,
        "reason": "a segment has no usage record",
    }


def test_with_nothing_superseded_both_views_agree() -> None:
    rows = [arow("d1"), arow("d2", "abstain", "abstained")]
    summary = summarize_answers(rows)  # no separate lines: the rows are every line
    every, latest = summary["operational_all_attempts"], summary["operational"]
    assert every["superseded"] == [] and every["lines"] == 2
    assert every["totals"]["requests"] == latest["requests"] == 2
    assert every["totals"]["http_429"] == latest["http_429"] == 0


def with_attempts(row: dict, *completion_tokens: int) -> dict:
    row["answer"]["attempts"] = [{"completion_tokens": n} for n in completion_tokens]
    return row


def test_near_cap_counts_records_at_80_percent_of_the_output_limit() -> None:
    rows = [
        with_attempts(arow("d1"), 1638),  # 79.98% of 2,048: below
        with_attempts(arow("d2"), 1639),  # the first token count at or above 80%
        with_attempts(arow("d3"), 1900, 2048),  # two attempts, counted once
        with_attempts(arow("d4", "abstain", "abstained", source="not_indexed")),  # no LLM call
    ]
    from eval.metrics import near_cap

    assert near_cap(rows, 2048) == {"threshold_tokens": 1639, "records": 2, "ids": ["d2", "d3"]}
    assert operational(rows, 2048)["near_cap"]["ids"] == ["d2", "d3"]


def test_sensitivity_view_counts_only_abstentions_the_model_chose() -> None:
    rows = [
        arow("a1", "abstain", "abstained", source="model"),  # model chose: true positive
        arow("a2", "abstain", "abstained", source="no_factual"),  # forced
        arow("a3", "abstain", "abstained", source="not_indexed"),  # forced, no LLM
        arow("a4", "abstain", "answered", blocking=["answered_on_abstain_record"]),
        arow("r1", "answer", "abstained", source="unparseable"),  # forced
        arow("r2", "answer", "abstained", source="model"),  # model chose: false positive
        arow("r3", "answer", "answered"),
        arow("r4", "answer", "abstained", source="integrity"),  # forced
    ]
    m = abstention_metrics(rows)
    # Main view: every pipeline abstention counts.
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 3, 1, 1)
    # Sensitivity view: forced abstentions are left out and listed by source.
    model = m["model_chosen_only"]
    assert (model["population"], model["decided"]) == (4, 4)
    assert (model["tp"], model["fp"], model["fn"], model["tn"]) == (1, 1, 1, 1)
    assert model["precision"] == 0.5 and model["recall"] == 0.5
    assert m["forced_abstentions"] == {
        "no_factual": ["a2"],
        "integrity": ["r4"],
        "unparseable": ["r1"],
        "not_indexed": ["a3"],
        "no_chunks": [],
    }


def test_answer_summary_carries_the_provisional_label() -> None:
    s = summarize_answers([arow("d1")])
    assert next(iter(s)) == "label" and s["label"].startswith("provisional (code-only)")
    assert "pending the judge (step 5d)" in s["label"]
    assert "pass_rate" not in str(s)
