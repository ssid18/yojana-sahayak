"""Eval metrics (pure functions, no I/O). Definitions: eval/SCORING.md §3-§4.

Retrieval metrics (both modes) first; full-mode answer metrics (provisional, code-only)
follow under "answers".

Per record (gold chunk set G, non-empty):
- Recall@5: gold_mode `any` -> 1 if any chunk of G is in the top 5, else 0;
  gold_mode `all` -> |G ∩ top 5| / |G|.
- MRR@10: 1 / rank of the first chunk of G in the top 10, 0 if none (both modes).
  A ranked list shorter than 10 (questions retrieved per scheme, 3 per scheme) simply
  has no later ranks: missing ranks count as misses. List lengths are reported.
- Gold in context: 1 if any chunk of G is in the final set given to the LLM.
- Evidence completeness (gold_mode `all` only): 1 if every chunk of G is in that set.

Headline numbers use `ready` records with non-empty gold only. Drafts with gold are
computed and reported separately; unlabelled answerable records are excluded and listed;
abstain / follow_up records have no gold by design. Means are per record (each record
weighs 1). A record with several expected schemes counts once under each of them.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from eval.dataset import NO_GOLD

RECALL_K = 5
MRR_K = 10
METRICS = ("recall_at_5", "rr_at_10", "gold_in_context", "evidence_complete")


def _check_gold(gold: Sequence[str]) -> set[str]:
    if not gold:
        raise ValueError("retrieval metrics need at least one gold chunk")
    return set(gold)


def gold_ranks(ranked: Sequence[str], gold: Sequence[str]) -> dict[str, int | None]:
    """1-based rank of each gold chunk in `ranked`, None if it is not there."""
    position = {chunk_id: i for i, chunk_id in enumerate(ranked, 1)}
    return {g: position.get(g) for g in gold}


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], mode: str, k: int = RECALL_K) -> float:
    gold_set = _check_gold(gold)
    found = gold_set & set(ranked[:k])
    if mode == "any":
        return 1.0 if found else 0.0
    if mode == "all":
        return len(found) / len(gold_set)
    raise ValueError(f"unknown gold_mode {mode!r}")


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str], k: int = MRR_K) -> float:
    gold_set = _check_gold(gold)
    for rank, chunk_id in enumerate(ranked[:k], 1):
        if chunk_id in gold_set:
            return 1.0 / rank
    return 0.0


def gold_in_context(context: Sequence[str], gold: Sequence[str]) -> bool:
    return bool(_check_gold(gold) & set(context))


def evidence_complete(context: Sequence[str], gold: Sequence[str]) -> bool:
    return _check_gold(gold) <= set(context)


def record_metrics(
    ranked: Sequence[str], context: Sequence[str], gold: Sequence[str], mode: str
) -> dict:
    """All retrieval metrics for one record. `ranked`: the top-10 metrics list;
    `context`: the final set the pipeline gives the LLM."""
    ranks = gold_ranks(ranked, gold)
    found = [r for r in ranks.values() if r is not None]
    return {
        "recall_at_5": recall_at_k(ranked, gold, mode),
        "rr_at_10": reciprocal_rank(ranked, gold),
        "gold_in_context": gold_in_context(context, gold),
        "evidence_complete": evidence_complete(context, gold) if mode == "all" else None,
        "first_gold_rank": min(found) if found else None,
        "gold_ranks": ranks,
        "list_length": len(ranked),
        "context_length": len(context),
    }


def exclusion(behaviour: str, status: str, gold: Sequence[str]) -> str | None:
    """Why a record is not in the headline retrieval metrics (None: it is)."""
    if behaviour in NO_GOLD:
        return "no_gold_by_design"
    if not gold:
        return "unlabelled"
    if status != "ready":
        return "draft"
    return None


# ---------------------------------------------------------------- aggregation


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def metric_block(rows: Iterable[dict]) -> dict:
    """Means over records that have metrics. Evidence completeness counts only
    gold_mode `all` records, so it carries its own n."""
    rows = [r for r in rows if r.get("metrics")]
    complete = [float(r["metrics"]["evidence_complete"]) for r in rows if r["gold_mode"] == "all"]
    return {
        "n": len(rows),
        "recall_at_5": _mean([r["metrics"]["recall_at_5"] for r in rows]),
        "mrr_at_10": _mean([r["metrics"]["rr_at_10"] for r in rows]),
        "gold_in_context": _mean([float(r["metrics"]["gold_in_context"]) for r in rows]),
        "evidence_complete": {"n": len(complete), "value": _mean(complete)},
    }


def _groups(
    rows: list[dict],
    key: Callable[[dict], Iterable[str]],
    block: Callable[[list[dict]], dict] = metric_block,
) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        for value in key(row):
            grouped.setdefault(value, []).append(row)
    return {value: block(grouped[value]) for value in sorted(grouped)}


def _lengths(rows: list[dict], field: str) -> dict[str, int]:
    counts: dict[int, int] = {}
    for row in rows:
        length = row["metrics"][field]
        counts[length] = counts.get(length, 0) + 1
    return {str(n): counts[n] for n in sorted(counts, reverse=True)}


def summarize_retrieval(rows: list[dict]) -> dict:
    """Retrieval summary from per-record result rows (one row per record id).

    A row needs: id, record_status, expected_behaviour, language, expected_schemes,
    gold_mode, excluded (see `exclusion`) and metrics (None when there is no gold)."""
    headline = [r for r in rows if r["excluded"] is None]
    drafts = [r for r in rows if r["excluded"] == "draft"]
    excluded: dict[str, list[str]] = {"no_gold_by_design": [], "unlabelled": [], "draft": []}
    for row in rows:
        if row["excluded"] is not None:
            excluded[row["excluded"]].append(row["id"])
    return {
        "headline": metric_block(headline),
        "by_gold_mode": _groups(headline, lambda r: [r["gold_mode"]]),
        "by_scheme": _groups(headline, lambda r: r["expected_schemes"] or ["(none)"]),
        "by_language": _groups(headline, lambda r: [r["language"]]),
        "by_behaviour": _groups(headline, lambda r: [r["expected_behaviour"]]),
        "by_category": _groups(headline, lambda r: r.get("categories") or ["(none)"]),
        "drafts": metric_block(drafts),
        "excluded": excluded,
        "list_lengths": _lengths(headline, "list_length"),
        "short_lists": sum(1 for r in headline if r["metrics"]["list_length"] < MRR_K),
        "context_lengths": _lengths(headline, "context_length"),
    }


# ---------------------------------------------------------------- answers (full mode)
#
# Provisional and code-only: no pass rates. A full-mode row also needs: status
# (answered / abstained / error), answer (the pipeline result), provisional
# (eval/checks.py), pacing (eval/pacing.py usage) and timings_ms (retrieval, llm, wall).


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100): the smallest value with at least q% of the
    values at or below it. None when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _classification(row: dict) -> str:
    return row["provisional"]["abstention"]["classification"]


def _literal_flags(row: dict) -> list[str]:
    return [m["item"] for m in row["provisional"]["must_not_contain"] if m["literal_match"]]


def answer_block(rows: list[dict]) -> dict:
    """Status counts and provisional findings for a group of records."""
    status = Counter(r["status"] for r in rows)
    sources = Counter(r["answer"]["abstain_source"] for r in rows if r["status"] == "abstained")
    blocking = Counter(code for r in rows for code in r["provisional"]["blocking"])
    return {
        "n": len(rows),
        "answered": status["answered"],
        "abstained": status["abstained"],
        "error": status["error"],
        "abstained_by_source": dict(sorted(sources.items())),
        "blocking": dict(sorted(blocking.items())),
        "must_not_contain_literal": sum(1 for r in rows if _literal_flags(r)),
        "notices_shown": sum(1 for r in rows if r["provisional"]["staleness"]["notices_shown"]),
    }


PROVISIONAL_LABEL = (
    "provisional (code-only): status counts, code labels and abstention precision/recall; "
    "no pass rates. Behaviour pass, answer accuracy and citation precision are pending the "
    "judge (step 5d)."
)
# Pipeline abstentions the model did not choose (abstain=true is the model's own choice).
FORCED_SOURCES = ("no_factual", "integrity", "unparseable", "not_indexed", "no_chunks")


def _forced(row: dict) -> bool:
    return row["status"] == "abstained" and row["answer"]["abstain_source"] != "model"


def _confusion(decided: list[dict], abstained: Callable[[dict], bool]) -> dict:
    def ids(positive: bool, predicted: bool) -> list[str]:
        return [
            r["id"]
            for r in decided
            if (r["expected_behaviour"] == "abstain") == positive and abstained(r) == predicted
        ]

    tp, fp, fn, tn = ids(True, True), ids(False, True), ids(True, False), ids(False, False)
    return {
        "decided": len(decided),
        "tp": len(tp),
        "fp": len(fp),
        "fn": len(fn),
        "tn": len(tn),
        "precision": _rate(len(tp), len(tp) + len(fp)),
        "recall": _rate(len(tp), len(tp) + len(fn)),
        "answered_on_abstain": fn,
        "abstained_on_answerable": fp,
    }


def abstention_metrics(rows: list[dict]) -> dict:
    """§4: positive class = `abstain` records; population = ready, non-error records
    excluding follow_up. Records answered with no factual sentence wait for the judge
    and are listed, not counted.

    Main view: every pipeline abstention counts as an abstention. Sensitivity view
    (`model_chosen_only`): only abstentions the model chose (abstain=true) count; records
    the pipeline forced to abstain (FORCED_SOURCES) are left out of that view and listed
    by source in `forced_abstentions`."""
    population = [
        r
        for r in rows
        if r["record_status"] == "ready"
        and r["status"] != "error"
        and r["expected_behaviour"] != "follow_up"
    ]
    decided = [r for r in population if _classification(r) in ("abstention", "non_abstention")]
    by_behaviour = {}
    for behaviour in sorted({r["expected_behaviour"] for r in population}):
        group = [r for r in population if r["expected_behaviour"] == behaviour]
        by_behaviour[behaviour] = {
            "n": len(group),
            "abstained": sum(1 for r in group if _classification(r) == "abstention"),
            "pending_judge": sum(1 for r in group if _classification(r) == "needs_judge"),
        }
    forced = {
        source: [
            r["id"] for r in population if _forced(r) and r["answer"]["abstain_source"] == source
        ]
        for source in FORCED_SOURCES
    }
    model_decided = [r for r in decided if not _forced(r)]
    return {
        "population": len(population),
        **_confusion(decided, lambda r: _classification(r) == "abstention"),
        "pending_judge": [r["id"] for r in population if _classification(r) == "needs_judge"],
        "by_behaviour": by_behaviour,
        "model_chosen_only": {
            "population": len([r for r in population if not _forced(r)]),
            **_confusion(model_decided, lambda r: r["status"] == "abstained"),
        },
        "forced_abstentions": forced,
    }


def follow_up_section(rows: list[dict]) -> dict:
    """follow_up records (ready), reported on their own: expected to fail until Week 4."""
    group = [
        r for r in rows if r["record_status"] == "ready" and r["expected_behaviour"] == "follow_up"
    ]
    abstained = [r["id"] for r in group if r["status"] == "abstained"]
    answered = [r["id"] for r in group if r["status"] == "answered"]
    return {
        "n": len(group),
        "abstained": abstained,
        "answered": answered,
        "error": [r["id"] for r in group if r["status"] == "error"],
        "abstention_rate": _rate(len(abstained), len(abstained) + len(answered)),
    }


def _stats(values: list[int]) -> dict:
    return {"total": sum(values), "mean": _mean(values), "p95": percentile(values, 95)}


def near_cap(rows: list[dict], max_completion_tokens: int | None) -> dict:
    """Records with an attempt whose completion used >= 80% of the output limit."""
    if not max_completion_tokens:
        return {"threshold_tokens": None, "records": 0, "ids": []}
    threshold = math.ceil(0.8 * max_completion_tokens)
    ids = [
        r["id"]
        for r in rows
        if any(a["completion_tokens"] >= threshold for a in r["answer"]["attempts"])
    ]
    return {"threshold_tokens": threshold, "records": len(ids), "ids": ids}


def operational(rows: list[dict], max_completion_tokens: int | None = None) -> dict:
    """The latest line per record only (lines superseded on resume are in
    operational_all_attempts). Latency is retrieval + LLM time for records that called
    the LLM (not errors): it leaves out pacing waits and 429 back-off, which are reported
    separately. HTTP 429s and transport retries are the provider's own counts per call,
    failed calls included."""
    integrity = [r["provisional"]["integrity"] for r in rows]
    llm_rows = [r for r in rows if r["provisional"]["integrity"]["llm_called"]]
    latency = [
        r["timings_ms"]["retrieval"] + r["timings_ms"]["llm"]
        for r in llm_rows
        if r["status"] != "error"
    ]
    calls = [c for r in rows for c in r["pacing"]["calls"]]
    measured = [c for c in calls if c["prompt_tokens"] is not None]
    attempts = sum(i["attempts"] for i in integrity)
    length = sum(i["length_finishes"] for i in integrity)
    length_records = sum(1 for i in integrity if i["length_finishes"])
    rules: Counter = Counter()
    for i in integrity:
        rules.update(i["dropped_by_rule"])
    return {
        "records": len(rows),
        "llm_records": len(llm_rows),
        "latency_ms": {
            "n": len(latency),
            "p50": percentile(latency, 50),
            "p95": percentile(latency, 95),
        },
        "wall_s": round(sum(r["timings_ms"]["wall"] for r in rows) / 1000, 1),
        "pacing_wait_s": round(sum(r["pacing"]["wait_s"] for r in rows), 2),
        "requests": sum(r["pacing"]["requests"] for r in rows),
        "llm_calls": attempts,
        "answer_retries": sum(1 for i in integrity if i["retried"]),
        "transport_retries": sum(c.get("transport_retries") or 0 for c in calls),
        "http_429": sum((c.get("http_statuses") or []).count("429") for c in calls),
        "unparseable_attempts": sum(i["unparseable_attempts"] for i in integrity),
        "dropped": {
            "sentences": sum(i["dropped"] for i in integrity),
            "by_rule": dict(sorted(rules.items())),
        },
        "w1_warnings": {
            "total": sum(i["w1_warnings"] for i in integrity),
            "records": sum(1 for i in integrity if i["w1_warnings"]),
        },
        "labels": {
            "added": sum(i["labels_added"] for i in integrity),
            "rejected": sum(i["labels_rejected"] for i in integrity),
        },
        "finish_length": {
            "calls": attempts,
            "length": length,
            "per_call": _rate(length, attempts),
            "records": len(llm_rows),
            "records_with_length": length_records,
            "per_record": _rate(length_records, len(llm_rows)),
        },
        "tokens": {
            kind: _stats([i[f"{kind}_tokens"] for i in integrity if i["llm_called"]])
            for kind in ("prompt", "completion", "reasoning")
        },
        "prompt_estimate": {
            "calls": len(measured),
            "mean_estimated": _mean([c["estimated_prompt_tokens"] for c in measured]),
            "mean_actual": _mean([c["prompt_tokens"] for c in measured]),
        },
        "near_cap": near_cap(rows, max_completion_tokens),
    }


SEGMENT_USAGE_FIELDS = (
    "calls",
    "requests",
    "prompt_tokens",
    "completion_tokens",
    "http_429",
    "transport_retries",
)


def operational_all_attempts(lines: list[dict], segments: list[dict] | None) -> dict:
    """What the run used in total: every results line, including lines superseded on
    resume (a provider-error line is superseded when --resume re-runs that record).
    A failed call has no token counts, so it counts 0 tokens; its requests, HTTP 429s and
    transport retries count as the provider reported them. The totals are compared with
    the usage run.json recorded per segment as the run went."""
    last_line = {row["id"]: n for n, row in enumerate(lines, 1)}
    calls = [c for row in lines for c in row["pacing"]["calls"]]
    totals = {
        "calls": len(calls),
        "requests": sum(row["pacing"]["requests"] for row in lines),
        "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
        "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
        "http_429": sum((c.get("http_statuses") or []).count("429") for c in calls),
        "transport_retries": sum(c.get("transport_retries") or 0 for c in calls),
        "pacing_wait_s": round(sum(row["pacing"]["wait_s"] for row in lines), 2),
    }
    tolerance = wait_tolerance_s(len(calls), segments)
    return {
        "lines": len(lines),
        "superseded": [
            {"line": n, "id": row["id"], "status": row["status"]}
            for n, row in enumerate(lines, 1)
            if last_line[row["id"]] != n
        ],
        "totals": totals,
        "segments": compare_segments(totals, segments, tolerance),
    }


def wait_tolerance_s(calls: int, segments: list[dict] | None) -> float:
    """Largest possible difference between the lines' pacing waits and the segments'.

    Each call records its wait rounded to 0.01 s (error <= 0.005 s per call). A line's
    wait and the line total are sums of those 2-decimal values, so their rounding adds
    nothing. Each segment records its unrounded total rounded once (<= 0.005 s per
    segment). So |lines - segments| <= 0.005 * (calls + segments)."""
    return round(0.005 * (calls + len(segments or [])), 3)


def compare_segments(totals: dict, segments: list[dict] | None, wait_tolerance_s: float) -> dict:
    """Line totals against the sum of run.json's per-segment usage, field by field.
    Not compared when a segment has no usage record (e.g. it ended before the LLM
    provider was created)."""
    segments = segments or []
    fields = (*SEGMENT_USAGE_FIELDS, "pacing_wait_s")
    usages = [s.get("usage") for s in segments]
    if not segments or any(u is None or any(f not in u for f in fields) for u in usages):
        reason = "no segments recorded" if not segments else "a segment has no usage record"
        return {"segments": len(segments), "compared": False, "reason": reason}
    sums = {f: sum(u[f] for u in usages) for f in SEGMENT_USAGE_FIELDS}
    sums["pacing_wait_s"] = round(sum(u["pacing_wait_s"] for u in usages), 2)
    matches = {f: totals[f] == sums[f] for f in SEGMENT_USAGE_FIELDS}
    matches["pacing_wait_s"] = abs(totals["pacing_wait_s"] - sums["pacing_wait_s"]) <= (
        wait_tolerance_s + 1e-9
    )
    return {
        "segments": len(segments),
        "compared": True,
        "sums": sums,
        "matches": matches,
        "all_match": all(matches.values()),
        "pacing_wait_tolerance_s": wait_tolerance_s,
    }


def summarize_answers(
    rows: list[dict],
    max_completion_tokens: int | None = None,
    lines: list[dict] | None = None,
    segments: list[dict] | None = None,
) -> dict:
    """Full-mode answer summary from per-record rows: ready records overall and by
    behaviour, scheme and language; drafts separately; then abstention, follow_up,
    the judge's pending work and operational metrics. Labelled provisional throughout.

    `rows` is the latest line per record (the answers the summary is about); `lines` is
    every results line, superseded ones included, for the all-attempts usage view
    (default: `rows`, i.e. a run with nothing superseded)."""
    ready = [r for r in rows if r["record_status"] == "ready"]
    blocking: dict[str, list[str]] = {}
    for row in ready:
        for code in row["provisional"]["blocking"]:
            blocking.setdefault(code, []).append(row["id"])
    criteria = Counter(c for r in rows for c in r["provisional"]["judge_required"])
    return {
        "label": PROVISIONAL_LABEL,
        "overall": answer_block(ready),
        "by_behaviour": _groups(ready, lambda r: [r["expected_behaviour"]], answer_block),
        "by_scheme": _groups(ready, lambda r: r["expected_schemes"] or ["(none)"], answer_block),
        "by_language": _groups(ready, lambda r: [r["language"]], answer_block),
        "drafts": answer_block([r for r in rows if r["record_status"] != "ready"]),
        "blocking": dict(sorted(blocking.items())),
        "must_not_contain_literal": [
            {"id": r["id"], "items": _literal_flags(r)} for r in rows if _literal_flags(r)
        ],
        "errors": [r["id"] for r in rows if r["status"] == "error"],
        "abstention": abstention_metrics(rows),
        "follow_up": follow_up_section(rows),
        "pending_judge": {
            "records": sum(1 for r in rows if r["provisional"]["judge_required"]),
            "criteria": dict(sorted(criteria.items())),
        },
        "operational": operational(rows, max_completion_tokens),
        "operational_all_attempts": operational_all_attempts(
            rows if lines is None else lines, segments
        ),
    }
