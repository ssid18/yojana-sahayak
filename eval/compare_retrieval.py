"""Compare retrieval-only dev runs with a baseline run and apply the decision rule.

    uv run python -m eval.compare_retrieval <BASELINE_RUN_ID> <RUN_ID> [<RUN_ID> ...]

Reads only each run's run.json and results.jsonl (complete retrieval-only dev runs over
the same dataset and records). Nothing is written to the baseline. For every compared run
it writes comparison.json and comparison.md into that run's folder (no timestamps, so a
rebuild gives the same bytes):

- headline metrics against the baseline, overall, by language and by scheme (Recall@5,
  MRR@10, gold in context; eval/metrics.py);
- headline records that gained or lost a gold chunk in the top 5 (Recall@5 up or down)
  and in the passages given to the LLM (gold in context);
- whether retrieval is identical to the baseline record for record (scope, ranked list
  with scores, final passages, metrics);
- retrieval latency per question (the answer path's retrieval call), median and p95;
- for reranking runs, candidates reranked and chunks whose pair was truncated.

Decision rule (set before the runs), over the decisive records: the headline records
except romanised Hindi and Hinglish, which are directional only and decide nothing. A run
qualifies if more decisive records gain a gold chunk in the top 5 than lose one, and the
decisive records whose gold chunk reaches the LLM do not decline on balance. The
recommendation is the qualifying run with the largest net top-5 gain; ties go to fewer
top-5 losses, then to the lower median latency. It is printed, not written to any run
folder; if no run qualifies, dense stays.

Amended 2026-11-29, after the dev runs and before any test run: a latency difference does
not break a tie between runs that rerank the same number of candidates (there it was timing
noise); the simpler variant is chosen instead (SIMPLEST_FIRST).
"""

import argparse
import json
import sys
from pathlib import Path

from eval.metrics import percentile, summarize_retrieval
from eval.run_eval import MODE_RETRIEVAL, REPORTS_DIR, RESULTS_FILE, RUN_FILE, RUN_ID, load_results

COMPARISON_JSON, COMPARISON_MD = "comparison.json", "comparison.md"
METRICS = ("recall_at_5", "mrr_at_10", "gold_in_context")
SAME_FIELDS = ("scope", "ranked", "context", "metrics")
DIRECTIONAL_LANGUAGES = ("hi-Latn", "hinglish")  # reported, but decide nothing
SIMPLEST_FIRST = ("dense", "hybrid", "dense + rerank", "hybrid + rerank")


class CompareError(Exception):
    pass


def load_run(root: Path, run_id: str) -> tuple[dict, dict[str, dict]]:
    match = RUN_ID.fullmatch(run_id)
    if not match or match.group(1) != "dev":
        raise CompareError(f"not a dev run id: {run_id!r}")
    run_dir = root / run_id
    if not (run_dir / RUN_FILE).is_file():
        raise CompareError(f"no run at {run_dir}")
    run = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    if run.get("mode") != MODE_RETRIEVAL or run.get("status") != "complete":
        raise CompareError(f"{run_id} is not a complete retrieval-only run")
    rows, _, partial = load_results(run_dir / RESULTS_FILE)
    selection = run["fingerprint"]["selection"]
    if partial or any(i not in rows for i in selection):
        raise CompareError(f"{run_id} has missing or incomplete result lines")
    return run, {i: rows[i] for i in selection}


def variant(run: dict) -> str:
    """dense / hybrid, plus rerank; runs made before these settings existed are dense."""
    settings = run.get("settings", {})
    name = settings.get("retrieval_mode", "dense")
    return f"{name} + rerank" if settings.get("retrieval_rerank") else name


def _metrics(block: dict | None) -> dict:
    block = block or {}
    return {"n": block.get("n", 0), **{m: block.get(m) for m in METRICS}}


def _pair(base: dict | None, other: dict | None) -> dict:
    b, o = _metrics(base), _metrics(other)
    delta = {
        m: None if b[m] is None or o[m] is None else o[m] - b[m]
        for m in METRICS  # differences of means over the same records
    }
    return {"n": o["n"] or b["n"], "baseline": b, "run": o, "delta": delta}


def _changes(base: dict[str, dict], other: dict[str, dict], ids: list[str]) -> dict:
    b = {i: base[i]["metrics"] for i in ids}
    o = {i: other[i]["metrics"] for i in ids}
    top5_gained = [i for i in ids if o[i]["recall_at_5"] > b[i]["recall_at_5"]]
    top5_lost = [i for i in ids if o[i]["recall_at_5"] < b[i]["recall_at_5"]]
    context_gained = [i for i in ids if o[i]["gold_in_context"] and not b[i]["gold_in_context"]]
    context_lost = [i for i in ids if b[i]["gold_in_context"] and not o[i]["gold_in_context"]]
    return {
        "records": len(ids),
        "top5": {
            "gained": top5_gained,
            "lost": top5_lost,
            "net": len(top5_gained) - len(top5_lost),
        },
        "context": {
            "gained": context_gained,
            "lost": context_lost,
            "net": len(context_gained) - len(context_lost),
        },
        "mrr": {
            "up": sum(1 for i in ids if o[i]["rr_at_10"] > b[i]["rr_at_10"]),
            "down": sum(1 for i in ids if o[i]["rr_at_10"] < b[i]["rr_at_10"]),
        },
    }


def _latency(rows: dict[str, dict]) -> dict:
    values = [r["timings_ms"]["retrieval"] for r in rows.values()]
    return {
        "records": len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "max_ms": max(values) if values else None,
    }


def _rerank(rows: dict[str, dict]) -> dict | None:
    info = [r["rerank"] for r in rows.values() if r.get("rerank") is not None]
    if not info:
        return None
    truncated = sorted({c for x in info for c in x["truncated"]})
    return {
        "records": len(info),
        "candidates": sum(x["candidates"] for x in info),
        "truncated_chunks": truncated,
        "records_with_truncation": sorted(
            i for i, r in rows.items() if (r.get("rerank") or {}).get("truncated")
        ),
    }


def compare(base_run: dict, base: dict[str, dict], run: dict, rows: dict[str, dict]) -> dict:
    for key in ("dataset_sha256", "selection"):
        if base_run["fingerprint"][key] != run["fingerprint"][key]:
            raise CompareError(f"{run['run_id']}: {key} differs from the baseline")
    b_sum, o_sum = (
        summarize_retrieval(list(base.values())),
        summarize_retrieval(list(rows.values())),
    )
    headline = [i for i, r in base.items() if r["excluded"] is None and r["metrics"]]
    changes = _changes(base, rows, headline)
    decisive = _changes(
        base, rows, [i for i in headline if base[i]["language"] not in DIRECTIONAL_LANGUAGES]
    )
    different = [i for i in base if any(base[i][f] != rows[i][f] for f in SAME_FIELDS)]
    return {
        "baseline_run_id": base_run["run_id"],
        "run_id": run["run_id"],
        "variant": variant(run),
        "baseline_variant": variant(base_run),
        "overall": _pair(b_sum["headline"], o_sum["headline"]),
        "by_language": {
            g: _pair(b_sum["by_language"].get(g), o_sum["by_language"].get(g))
            for g in sorted(set(b_sum["by_language"]) | set(o_sum["by_language"]))
        },
        "by_scheme": {
            g: _pair(b_sum["by_scheme"].get(g), o_sum["by_scheme"].get(g))
            for g in sorted(set(b_sum["by_scheme"]) | set(o_sum["by_scheme"]))
        },
        "changes": changes,
        "decisive_changes": decisive,
        "identical_to_baseline": not different,
        "records_differing": different,
        "latency": {"baseline": _latency(base), "run": _latency(rows)},
        "rerank": _rerank(rows),
        "rule": {
            "decisive_records": decisive["records"],
            "directional_languages": list(DIRECTIONAL_LANGUAGES),
            "qualifies": decisive["top5"]["net"] > 0 and decisive["context"]["net"] >= 0,
            "top5_net": decisive["top5"]["net"],
            "top5_lost": len(decisive["top5"]["lost"]),
            "context_net": decisive["context"]["net"],
        },
    }


def recommend(comparisons: list[dict]) -> tuple[dict | None, str]:
    """The recommended run and the reason (rule in the module docstring). The run is None
    if no run qualifies."""

    def standing(c: dict) -> tuple[int, int]:
        return -c["rule"]["top5_net"], c["rule"]["top5_lost"]

    def candidates(c: dict) -> int | None:
        return (c["rerank"] or {}).get("candidates")

    qualifying = [c for c in comparisons if c["rule"]["qualifies"]]
    if not qualifying:
        return None, "none qualifies; dense stays"
    best = min(standing(c) for c in qualifying)
    tied = [c for c in qualifying if standing(c) == best]
    if len(tied) == 1:
        return tied[0], "best on decisive records"
    fastest = min(tied, key=lambda c: c["latency"]["run"]["p50_ms"])
    peers = [c for c in tied if candidates(c) and candidates(c) == candidates(fastest)]
    if len(peers) < 2:
        return fastest, f"tie on decisive records; {fastest['variant']} has the lower latency"
    simplest = min(peers, key=lambda c: SIMPLEST_FIRST.index(c["variant"]))
    return (
        simplest,
        f"tie on decisive records; {simplest['variant']} chosen as the simpler variant",
    )


# ---------------------------------------------------------------- markdown


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _pts(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}"


def _mrr(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _dmrr(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f} ms"


HEAD = (
    "| Group | n | Recall@5 | Δ pts | MRR@10 | Δ | Gold in context | Δ pts |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|"
)


def _row(name: str, p: dict) -> str:
    r, d = p["run"], p["delta"]
    return (
        f"| {name} | {p['n']} | {_pct(r['recall_at_5'])} | {_pts(d['recall_at_5'])} "
        f"| {_mrr(r['mrr_at_10'])} | {_dmrr(d['mrr_at_10'])} | {_pct(r['gold_in_context'])} "
        f"| {_pts(d['gold_in_context'])} |"
    )


def render(c: dict) -> str:
    ch, dec, lat, rule = c["changes"], c["decisive_changes"], c["latency"], c["rule"]
    base = c["overall"]["baseline"]
    out = [
        f"# Retrieval comparison: {c['run_id']} ({c['variant']})",
        "",
        f"Against baseline {c['baseline_run_id']} ({c['baseline_variant']}): Recall@5 "
        f"{_pct(base['recall_at_5'])}, MRR@10 {_mrr(base['mrr_at_10'])}, gold in context "
        f"{_pct(base['gold_in_context'])} over {base['n']} headline records.",
        "",
        f"Identical to the baseline record for record: {'yes' if c['identical_to_baseline'] else 'no'}"
        + (
            ""
            if c["identical_to_baseline"]
            else f" ({len(c['records_differing'])} records differ)."
        ),
        "",
        "## Metrics against the baseline",
        "",
        HEAD,
        _row("all", c["overall"]),
    ]
    for title, key in (("language", "by_language"), ("scheme", "by_scheme")):
        out += ["", f"### By {title}", "", HEAD]
        out += [_row(g, p) for g, p in c[key].items()]
    out += [
        "",
        "Δ: this run minus the baseline. Romanised Hindi (hi-Latn) and Hinglish are "
        "directional only and decide nothing.",
        "",
        f"## Records gained and lost ({ch['records']} headline records)",
        "",
        f"- Gold chunk in the top 5: gained {len(ch['top5']['gained'])} "
        f"({_ids(ch['top5']['gained'])}); lost {len(ch['top5']['lost'])} "
        f"({_ids(ch['top5']['lost'])}); net {ch['top5']['net']:+d}",
        f"- Gold chunk reached the LLM: gained {len(ch['context']['gained'])} "
        f"({_ids(ch['context']['gained'])}); lost {len(ch['context']['lost'])} "
        f"({_ids(ch['context']['lost'])}); net {ch['context']['net']:+d}",
        f"- Reciprocal rank: up on {ch['mrr']['up']}, down on {ch['mrr']['down']}",
        "",
        "## Latency (retrieval for the answer path, per question)",
        "",
        f"- This run: median {_ms(lat['run']['p50_ms'])}, p95 {_ms(lat['run']['p95_ms'])}, "
        f"max {_ms(lat['run']['max_ms'])} ({lat['run']['records']} questions)",
        f"- Baseline: median {_ms(lat['baseline']['p50_ms'])}, p95 "
        f"{_ms(lat['baseline']['p95_ms'])}",
    ]
    rr = c["rerank"]
    if rr:
        out += [
            "",
            "## Reranker",
            "",
            f"- Candidates reranked: {rr['candidates']} over {rr['records']} questions",
            f"- Chunks whose question + passage exceeded the length limit (truncated): "
            f"{len(rr['truncated_chunks'])} ({_ids(rr['truncated_chunks'])}), in "
            f"{len(rr['records_with_truncation'])} questions",
        ]
    out += [
        "",
        "## Decision rule",
        "",
        f"Over the {rule['decisive_records']} decisive records (headline records except "
        f"{' and '.join(rule['directional_languages'])}):",
        "",
        f"- Gold chunk in the top 5: gained {_ids(dec['top5']['gained'])}; "
        f"lost {_ids(dec['top5']['lost'])}",
        f"- Gold chunk reached the LLM: gained {_ids(dec['context']['gained'])}; "
        f"lost {_ids(dec['context']['lost'])}",
        f"- Top-5 net {rule['top5_net']:+d} (must be positive); gold-in-context net "
        f"{rule['context_net']:+d} (must not be negative): "
        f"**{'qualifies' if rule['qualifies'] else 'does not qualify'}**",
    ]
    return "\n".join(out) + "\n"


def write(run_dir: Path, c: dict) -> None:
    (run_dir / COMPARISON_JSON).write_text(
        json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (run_dir / COMPARISON_MD).write_text(render(c), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # redirected output on Windows defaults to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("baseline", help="baseline retrieval-only dev run id")
    parser.add_argument("runs", nargs="+", help="retrieval-only dev run ids to compare")
    parser.add_argument("--out", type=Path, help="parent folder of the runs (default eval/reports)")
    args = parser.parse_args(argv)
    root = args.out or REPORTS_DIR
    if args.baseline in args.runs:
        parser.error("the baseline cannot be compared with itself")
    try:
        base_run, base = load_run(root, args.baseline)
        comparisons = []
        for run_id in args.runs:
            run, rows = load_run(root, run_id)
            c = compare(base_run, base, run, rows)
            write(root / run_id, c)
            comparisons.append(c)
    except CompareError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Baseline {args.baseline} ({variant(base_run)})")
    for c in comparisons:
        o, ch, rule = c["overall"], c["changes"], c["rule"]
        print(
            f"- {c['run_id']} ({c['variant']}): Recall@5 {_pct(o['run']['recall_at_5'])} "
            f"({_pts(o['delta']['recall_at_5'])} pts), top-5 net {ch['top5']['net']:+d}, "
            f"context net {ch['context']['net']:+d}, median "
            f"{_ms(c['latency']['run']['p50_ms'])}; on {rule['decisive_records']} decisive "
            f"records top-5 net {rule['top5_net']:+d}, lost {rule['top5_lost']}, context net "
            f"{rule['context_net']:+d}: "
            f"{'qualifies' if rule['qualifies'] else 'does not qualify'}"
            + (" · identical to the baseline" if c["identical_to_baseline"] else "")
        )
    best, reason = recommend(comparisons)
    print(
        f"Recommendation: {best['run_id']} ({best['variant']}): {reason}"
        if best
        else f"Recommendation: {reason}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
