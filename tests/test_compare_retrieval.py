"""eval/compare_retrieval.py on fictional retrieval-only runs: metric deltas, records gained
and lost, identity with the baseline, latency, truncation, the decision rule and the
recommendation. Nothing is written to the baseline."""

import copy
import json
from pathlib import Path

import pytest

import eval.compare_retrieval as cr

BASE = "20261106T131855Z_dev_retrieval"
SELECTION = ["d1", "d2", "d3", "d4", "d5"]


def row(
    rid: str,
    language: str,
    recall: float,
    in_context: bool,
    rr: float,
    latency: float = 100.0,
) -> dict:
    return {
        "id": rid,
        "question": f"question {rid}",
        "record_status": "ready",
        "expected_behaviour": "answer",
        "language": language,
        "script": "Latn",
        "categories": [],
        "expected_schemes": ["pmay_u"],
        "gold_mode": "any",
        "gold_chunk_ids": ["g"],
        "excluded": None,
        "scope": {"mode": "unscoped", "queried": ["pmay_u"], "not_indexed": []},
        "ranked": [{"chunk_id": "g" if recall else "x", "scheme_id": "pmay_u", "score": 0.5}],
        "context": ["g"] if in_context else ["x"],
        "metrics": {
            "recall_at_5": recall,
            "rr_at_10": rr,
            "gold_in_context": in_context,
            "evidence_complete": None,
            "first_gold_rank": 1 if recall else None,
            "gold_ranks": {"g": 1 if recall else None},
            "list_length": 1,
            "context_length": 1,
        },
        "timings_ms": {"retrieval": latency},
        "completed_at": "2026-11-28T00:00:00+00:00",
    }


def baseline_rows() -> dict[str, dict]:
    rows = {
        "d1": row("d1", "en", 1.0, True, 1.0),
        "d2": row("d2", "en", 0.0, False, 0.0),
        "d3": row("d3", "hinglish", 0.0, False, 0.0),
        "d4": row("d4", "en", 1.0, True, 0.5),
        "d5": row("d5", "en", 0.0, False, 0.0),
    }
    rows["d5"] |= {
        "expected_behaviour": "abstain",
        "excluded": "no_gold_by_design",
        "metrics": None,
    }
    return rows


def write_run(root: Path, run_id: str, rows: dict, **settings) -> Path:  # noqa: ANN003
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    run = {
        "run_id": run_id,
        "mode": "retrieval_only",
        "status": "complete",
        "settings": settings,
        "fingerprint": {"dataset_sha256": "abc", "selection": list(SELECTION)},
    }
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(rows[i]) + "\n" for i in SELECTION), encoding="utf-8"
    )
    return run_dir


def snapshot(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


@pytest.fixture
def runs(tmp_path: Path) -> dict:
    base = baseline_rows()
    hybrid = copy.deepcopy(base)
    hybrid["d2"] = row("d2", "en", 1.0, True, 1.0, 120.0)  # gains both
    hybrid["d3"] = row("d3", "hinglish", 1.0, False, 0.5, 120.0)  # gains the top 5 only
    hybrid["d4"] = row("d4", "en", 0.0, True, 0.0, 120.0)  # loses the top 5, keeps context
    rerank = copy.deepcopy(base)
    rerank["d2"] = row("d2", "en", 1.0, False, 1.0, 900.0)  # gains the top 5 only
    rerank["d1"] = row("d1", "en", 1.0, False, 1.0, 900.0)  # gold no longer reaches the LLM
    rerank["d3"] = row("d3", "hinglish", 0.0, False, 0.0, 900.0) | {
        "rerank": {"candidates": 60, "truncated": ["c9", "c2"]}
    }
    rerank["d4"] |= {"rerank": {"candidates": 40, "truncated": ["c2"]}}
    ids = {
        "base": BASE,
        "dense": "20261128T100000Z_dev_retrieval",
        "hybrid": "20261128T110000Z_dev_retrieval",
        "rerank": "20261128T120000Z_dev_retrieval",
    }
    write_run(tmp_path, ids["base"], base, retrieval_top_k=8)  # made before the new settings
    write_run(tmp_path, ids["dense"], copy.deepcopy(base), retrieval_mode="dense")
    write_run(tmp_path, ids["hybrid"], hybrid, retrieval_mode="hybrid", retrieval_rerank=False)
    write_run(tmp_path, ids["rerank"], rerank, retrieval_mode="dense", retrieval_rerank=True)
    return {"root": tmp_path, **ids}


def compare(env: dict, *names: str) -> tuple[int, list[dict]]:
    run_ids = [env[n] for n in names]
    code = cr.main([env["base"], *run_ids, "--out", str(env["root"])])
    out = [
        json.loads((env["root"] / r / cr.COMPARISON_JSON).read_text(encoding="utf-8"))
        for r in run_ids
    ]
    return code, out


def test_gains_losses_deltas_and_the_rule(runs: dict) -> None:
    code, (h,) = compare(runs, "hybrid")
    assert code == 0 and h["variant"] == "hybrid" and h["baseline_variant"] == "dense"
    ch = h["changes"]
    assert ch["headline_records"] == 4  # d5 has no gold by design
    assert (ch["top5"]["gained"], ch["top5"]["lost"], ch["top5"]["net"]) == (
        ["d2", "d3"],
        ["d4"],
        1,
    )
    assert (ch["context"]["gained"], ch["context"]["lost"], ch["context"]["net"]) == (["d2"], [], 1)
    assert ch["mrr"] == {"up": 2, "down": 1}
    o = h["overall"]
    assert o["baseline"]["recall_at_5"] == pytest.approx(0.5)
    assert o["run"]["recall_at_5"] == pytest.approx(0.75)
    assert o["delta"]["recall_at_5"] == pytest.approx(0.25)
    assert h["by_language"]["hinglish"]["delta"]["recall_at_5"] == pytest.approx(1.0)
    assert set(h["by_scheme"]) == {"pmay_u"}
    assert h["rule"] == {"qualifies": True, "top5_net": 1, "top5_lost": 1, "context_net": 1}
    assert h["identical_to_baseline"] is False and h["records_differing"] == ["d2", "d3", "d4"]
    assert h["rerank"] is None


def test_a_context_loss_disqualifies_and_truncation_is_reported(runs: dict) -> None:
    _, (r,) = compare(runs, "rerank")
    assert r["variant"] == "dense + rerank"
    assert r["rule"]["top5_net"] == 1 and r["rule"]["context_net"] == -1
    assert r["rule"]["qualifies"] is False
    assert r["rerank"] == {
        "records": 2,
        "candidates": 100,
        "truncated_chunks": ["c2", "c9"],
        "records_with_truncation": ["d3", "d4"],
    }
    assert r["latency"]["run"]["p50_ms"] == 900.0 and r["latency"]["baseline"]["p50_ms"] == 100.0


def test_an_identical_rerun_is_detected_and_does_not_qualify(runs: dict) -> None:
    _, (d,) = compare(runs, "dense")
    assert d["identical_to_baseline"] is True and d["records_differing"] == []
    assert d["rule"]["qualifies"] is False and d["changes"]["top5"]["net"] == 0


def test_the_recommendation_follows_the_rule_and_its_tie_breaks(
    runs: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    code, comparisons = compare(runs, "dense", "hybrid", "rerank")
    assert code == 0
    assert cr.recommend(comparisons)["run_id"] == runs["hybrid"]
    printed = capsys.readouterr().out
    assert f"Recommendation: {runs['hybrid']} (hybrid)" in printed

    def fake(run_id: str, net: int, lost: int, p50: float) -> dict:
        return {
            "run_id": run_id,
            "rule": {"qualifies": True, "top5_net": net, "top5_lost": lost},
            "latency": {"run": {"p50_ms": p50}},
        }

    assert cr.recommend([fake("a", 2, 3, 10), fake("b", 2, 1, 900)])["run_id"] == "b"
    assert cr.recommend([fake("a", 2, 1, 50), fake("b", 2, 1, 40)])["run_id"] == "b"
    assert cr.recommend([fake("a", 1, 0, 1), fake("b", 3, 2, 9)])["run_id"] == "b"
    assert cr.recommend([]) is None


def test_nothing_is_written_to_the_baseline_and_rebuilds_are_identical(runs: dict) -> None:
    base_dir = runs["root"] / runs["base"]
    before = snapshot(base_dir)
    compare(runs, "hybrid")
    first = snapshot(runs["root"] / runs["hybrid"])
    compare(runs, "hybrid")
    assert snapshot(runs["root"] / runs["hybrid"]) == first
    assert snapshot(base_dir) == before
    md = first[cr.COMPARISON_MD].decode("utf-8")
    assert "| all | 4 | 75.0% | +25.0 |" in md
    assert "- Gold chunk in the top 5: gained 2 (d2, d3); lost 1 (d4); net +1" in md
    assert "**qualifies**" in md


def test_runs_that_cannot_be_compared_are_refused(
    runs: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    other = "20261128T130000Z_dev_retrieval"
    rows = baseline_rows()
    run_dir = write_run(runs["root"], other, rows)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run["fingerprint"]["selection"] = SELECTION[:4]
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    assert cr.main([runs["base"], other, "--out", str(runs["root"])]) == 1
    assert "selection differs" in capsys.readouterr().err

    run |= {"mode": "full", "fingerprint": {"dataset_sha256": "abc", "selection": SELECTION}}
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    assert cr.main([runs["base"], other, "--out", str(runs["root"])]) == 1
    assert "not a complete retrieval-only run" in capsys.readouterr().err

    assert (
        cr.main([runs["base"], "20261128T130000Z_test_retrieval", "--out", str(runs["root"])]) == 1
    )
    with pytest.raises(SystemExit):
        cr.main([runs["base"], runs["base"]])
