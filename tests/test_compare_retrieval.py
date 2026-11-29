"""eval/compare_retrieval.py on fictional retrieval-only runs: metric deltas, records gained
and lost, identity with the baseline, latency, truncation, the decision rule and the
recommendation. Nothing is written to the baseline."""

import copy
import json
from pathlib import Path

import pytest

import eval.compare_retrieval as cr

BASE = "20261106T131855Z_dev_retrieval"
SELECTION = ["d1", "d2", "d3", "d4", "d5", "d6"]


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
        "d6": row("d6", "en", 0.0, False, 0.0),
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
    hybrid["d6"] = row("d6", "en", 1.0, False, 0.25, 120.0)  # gains the top 5 only
    rerank = copy.deepcopy(base)
    rerank["d2"] = row("d2", "en", 1.0, False, 1.0, 900.0)  # gains the top 5 only
    rerank["d1"] = row("d1", "en", 1.0, False, 1.0, 900.0)  # gold no longer reaches the LLM
    rerank["d3"] = row("d3", "hinglish", 0.0, False, 0.0, 900.0) | {
        "rerank": {"candidates": 60, "truncated": ["c9", "c2"]}
    }
    rerank["d4"] |= {"rerank": {"candidates": 40, "truncated": ["c2"]}}
    rerank["d6"] = row("d6", "en", 0.0, False, 0.0, 900.0)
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
    assert ch["records"] == 5  # d5 has no gold by design
    assert (ch["top5"]["gained"], ch["top5"]["lost"], ch["top5"]["net"]) == (
        ["d2", "d3", "d6"],
        ["d4"],
        2,
    )
    assert (ch["context"]["gained"], ch["context"]["lost"], ch["context"]["net"]) == (["d2"], [], 1)
    assert ch["mrr"] == {"up": 3, "down": 1}
    o = h["overall"]
    assert o["baseline"]["recall_at_5"] == pytest.approx(0.4)
    assert o["run"]["recall_at_5"] == pytest.approx(0.8)
    assert o["delta"]["recall_at_5"] == pytest.approx(0.4)
    assert h["by_language"]["hinglish"]["delta"]["recall_at_5"] == pytest.approx(1.0)
    assert set(h["by_scheme"]) == {"pmay_u"}
    assert h["decisive_changes"]["top5"] == {"gained": ["d2", "d6"], "lost": ["d4"], "net": 1}
    assert h["rule"] == {
        "decisive_records": 4,  # d3 is Hinglish: reported, not decisive
        "directional_languages": ["hi-Latn", "hinglish"],
        "qualifies": True,
        "top5_net": 1,
        "top5_lost": 1,
        "context_net": 1,
    }
    assert h["identical_to_baseline"] is False
    assert h["records_differing"] == ["d2", "d3", "d4", "d6"]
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
    best, reason = cr.recommend(comparisons)
    assert best["run_id"] == runs["hybrid"] and reason == "best on decisive records"
    printed = capsys.readouterr().out
    assert f"Recommendation: {runs['hybrid']} (hybrid): best on decisive records" in printed

    assert picked(fake("a", 2, 3, 10), fake("b", 2, 1, 900)) == "b"
    assert picked(fake("a", 2, 1, 50), fake("b", 2, 1, 40)) == "b"
    assert picked(fake("a", 1, 0, 1), fake("b", 3, 2, 9)) == "b"
    assert cr.recommend([]) == (None, "none qualifies; dense stays")


def fake(
    run_id: str,
    net: int,
    lost: int,
    p50: float,
    variant: str = "hybrid",
    candidates: int | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "variant": variant,
        "rule": {"qualifies": True, "top5_net": net, "top5_lost": lost},
        "latency": {"run": {"p50_ms": p50}},
        "rerank": None if candidates is None else {"candidates": candidates},
    }


def picked(*comparisons: dict) -> str:
    return cr.recommend(list(comparisons))[0]["run_id"]


def test_latency_does_not_break_a_tie_between_runs_reranking_as_many_candidates() -> None:
    dense = fake("d", 4, 0, 83.0, "dense + rerank", 2523)
    hybrid = fake("h", 4, 0, 75.0, "hybrid + rerank", 2523)
    for order in ([dense, hybrid], [hybrid, dense]):
        best, reason = cr.recommend(order)
        assert best["run_id"] == "d"
        assert reason == "tie on decisive records; dense + rerank chosen as the simpler variant"
    # A different amount of reranking, or none: latency still decides.
    best, reason = cr.recommend([dense, fake("f", 4, 0, 40.0, "hybrid + rerank", 1000)])
    assert best["run_id"] == "f"
    assert reason == "tie on decisive records; hybrid + rerank has the lower latency"
    assert picked(fake("x", 4, 0, 9.0, "dense"), fake("y", 4, 0, 5.0, "hybrid")) == "y"
    # Simplicity never overrides a better result.
    assert picked(dense, fake("h", 5, 0, 99.0, "hybrid + rerank", 2523)) == "h"
    assert picked(fake("d", 4, 1, 1.0, "dense + rerank", 2523), hybrid) == "h"


@pytest.mark.parametrize("language", ["hi-Latn", "hinglish"])
def test_directional_groups_decide_nothing(tmp_path: Path, language: str) -> None:
    """Their gains cannot qualify a run or rank it higher and their losses cannot
    disqualify it, but the overall counts still show them."""
    base = baseline_rows()
    base["d3"] = row("d3", language, 0.0, False, 0.0)
    base["d4"] = row("d4", language, 1.0, True, 1.0)
    only_gain, gains, loses = (copy.deepcopy(base) for _ in range(3))
    only_gain["d3"] = row("d3", language, 1.0, True, 1.0)
    for rows in (gains, loses):
        rows["d2"] = row("d2", "en", 1.0, True, 1.0)
    gains["d3"] = row("d3", language, 1.0, True, 1.0)
    loses["d4"] = row("d4", language, 0.0, False, 0.0)
    write_run(tmp_path, BASE, base)
    out = []
    for day, rows in enumerate((only_gain, gains, loses), 21):
        run_id = f"202611{day}T100000Z_dev_retrieval"
        write_run(tmp_path, run_id, rows, retrieval_mode="hybrid")
        assert cr.main([BASE, run_id, "--out", str(tmp_path)]) == 0
        path = tmp_path / run_id / cr.COMPARISON_JSON
        out.append(json.loads(path.read_text(encoding="utf-8")))
    only_gain_c, gains_c, loses_c = out
    assert only_gain_c["changes"]["top5"]["gained"] == ["d3"]
    assert only_gain_c["rule"]["top5_net"] == 0 and only_gain_c["rule"]["qualifies"] is False
    assert loses_c["changes"]["context"]["lost"] == ["d4"] and loses_c["rule"]["qualifies"] is True
    assert gains_c["changes"]["top5"]["net"] == 2 and loses_c["changes"]["top5"]["net"] == 0
    assert gains_c["rule"] == loses_c["rule"]  # equal where it counts
    assert gains_c["rule"]["decisive_records"] == 3


def test_hindi_stays_decisive(tmp_path: Path) -> None:
    base = baseline_rows()
    base["d2"] = row("d2", "hi", 0.0, False, 0.0)
    rows = copy.deepcopy(base)
    rows["d2"] = row("d2", "hi", 1.0, True, 1.0)
    run_id = "20261128T100000Z_dev_retrieval"
    write_run(tmp_path, BASE, base)
    run_dir = write_run(tmp_path, run_id, rows, retrieval_mode="hybrid")
    assert cr.main([BASE, run_id, "--out", str(tmp_path)]) == 0
    c = json.loads((run_dir / cr.COMPARISON_JSON).read_text(encoding="utf-8"))
    assert c["decisive_changes"]["top5"]["gained"] == ["d2"] and c["rule"]["qualifies"] is True


def test_nothing_is_written_to_the_baseline_and_rebuilds_are_identical(runs: dict) -> None:
    base_dir = runs["root"] / runs["base"]
    before = snapshot(base_dir)
    compare(runs, "hybrid")
    first = snapshot(runs["root"] / runs["hybrid"])
    compare(runs, "hybrid")
    assert snapshot(runs["root"] / runs["hybrid"]) == first
    assert snapshot(base_dir) == before
    md = first[cr.COMPARISON_MD].decode("utf-8")
    assert "| all | 5 | 80.0% | +40.0 |" in md
    assert "- Gold chunk in the top 5: gained 3 (d2, d3, d6); lost 1 (d4); net +2" in md
    assert "Over the 4 decisive records (headline records except hi-Latn and hinglish):" in md
    assert "- Gold chunk in the top 5: gained d2, d6; lost d4" in md
    assert "directional only and decide nothing" in md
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
