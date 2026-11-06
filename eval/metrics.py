"""Retrieval metrics for eval runs (pure functions, no I/O). Definitions: eval/SCORING.md §3-§4.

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


def _groups(rows: list[dict], key: Callable[[dict], Iterable[str]]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        for value in key(row):
            grouped.setdefault(value, []).append(row)
    return {value: metric_block(grouped[value]) for value in sorted(grouped)}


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
