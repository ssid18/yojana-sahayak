"""Evidence for the pre-registered failure hypotheses (eval/HYPOTHESES.md).

Each section quotes its pre-registered rule verbatim from the pinned block, builds the
evidence table in code and, where the rule is mechanical, proposes a status. A proposed
status is reviewed by a person in the step 5d write-up; it is not a verdict on its own.

H5 and H6 follow the verdict rules added as dated amendments on 2026-11-09 (before any
judge call). H2b uses only the reading of discarded model output (`discarded_review.jsonl`:
a person's, or an agent's where a SCORING.md amendment allows it, marked as such); that
output never reaches the judge or any metric.
"""

import json
from pathlib import Path

from eval.dataset import EVAL_DIR
from eval.human_labels import reading_label
from eval.judge_scoring import ABSTAIN, RecordFacts, headline

HYPOTHESES_PATH = EVAL_DIR / "HYPOTHESES.md"
BEGIN, END = "<!-- pre-registration: begin -->\n", "\n<!-- pre-registration: end -->\n"
NEAR_CAP_TOKENS = 1639  # 80% of the answer run's 2,048-token limit (pre-registered)
H1_RECORDS = ("d001", "d002", "d004", "d009", "d021", "d025", "d005")
H1_PRIMARY_CONTROL, H1_WEAK_CONTROL = "d003", "d024"
H2_RECORDS = ("d016", "d017", "d062", "d080", "d081", "d095", "d097", "d098")
H2B_FORCED_SOURCES = ("no_factual", "integrity", "unparseable")
H4_RECORDS = ("d019", "d020", "d050", "d051", "d052", "d082", "d083", "d086")
ROMANISED = ("hi-Latn", "hinglish")
DISCARDED_REVIEW_IDS = {"H2b": ("d016", "d098"), "H6": ("d058", "d086")}
DISCARDED_FINDINGS = {
    "H2b": ("off_topic", "on_topic", "no_substantive_content"),
    "H6": ("real_content", "nothing_to_work_with"),
}
PILOT_VARIANCE_IDS = ("d002", "d016", "d031", "d082", "d090")
PROPOSED, PENDING = "proposed", "pending"

# What each status rests on: "judge" (judge labels decide it), "code" (code decides it;
# judge labels appear only as evidence), "reading" (the discarded-output reading) or
# "none" (no judge label at all).
JUDGE_DEPENDENCE = {
    "H1": "judge",
    "H2a": "code",
    "H2b": "reading",
    "H3": "code",
    "H4": "judge",
    "H5": "none",
    "H6": "judge",
}


def preregistered(path: Path = HYPOTHESES_PATH) -> dict[str, dict]:
    """H id -> {hypothesis, records, rule}, verbatim from the pinned block's table."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    block = text[text.index(BEGIN) + len(BEGIN) : text.index(END)]
    out = {}
    for line in block.split("\n"):
        if line.startswith("| H"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            out[cells[0]] = {"hypothesis": cells[1], "records": cells[2], "rule": cells[3]}
    return out


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


# ---------------------------------------------------------------- H5 (operational)


def h5_verdict(rows: list[dict]) -> dict:
    """`rows`: the answer run's final results line per record. Unit: a record with at
    least one LLM call; near-cap: any attempt used >= 1,639 completion tokens. Confirmed if
    the per_scheme near-cap rate is higher than the rest's; otherwise refuted.
    finish_reason=length counts are descriptive only."""
    groups: dict[str, dict] = {}
    for name in ("per_scheme", "rest"):
        groups[name] = {"records": 0, "near_cap": [], "finish_length": []}
    for row in rows:
        attempts = (row.get("answer") or {}).get("attempts") or []
        if not attempts:
            continue
        g = groups["per_scheme" if row["expected_behaviour"] == "per_scheme" else "rest"]
        g["records"] += 1
        if any(a["completion_tokens"] >= NEAR_CAP_TOKENS for a in attempts):
            g["near_cap"].append(row["id"])
        if any(a.get("finish_reason") == "length" for a in attempts):
            g["finish_length"].append(row["id"])
    for g in groups.values():
        g["rate"] = _rate(len(g["near_cap"]), g["records"])
    ps, rest = groups["per_scheme"], groups["rest"]
    if not ps["records"]:
        status = "not assessable"
    elif rest["rate"] is not None and ps["rate"] > rest["rate"]:
        status = "confirmed"
    else:
        status = "refuted"
    return {"status": status, "groups": groups, "threshold_tokens": NEAR_CAP_TOKENS}


# ---------------------------------------------------------------- H6 (judged + code)


def h6_verdict(scores: list[dict], facts: dict[str, RecordFacts]) -> dict:
    """Answerable records in the headline population; failure = behaviour pass false
    (judged or decided by code); not-scored records excluded and listed. Checked in order:
    refuted (romanised rate <= English rate, or strictly more than half of the romanised
    failures had gold in context), confirmed (romanised: failure rate without gold > with
    gold), otherwise inconclusive. Always directional (n = 10)."""
    population = [s for s in headline(scores) if s["behaviour"] != ABSTAIN]
    not_scored = [s["id"] for s in population if s["pass"] is None]
    unknown_gold = [
        s["id"]
        for s in population
        if facts[s["id"]].gold_in_context is None and s["pass"] is not None
    ]
    cells: dict[str, dict] = {}
    for s in population:
        f = facts[s["id"]]
        if s["pass"] is None or f.gold_in_context is None:
            continue
        group = "romanised" if f.language in ROMANISED else f.language
        key = f"{group}|{'gold' if f.gold_in_context else 'no_gold'}"
        cell = cells.setdefault(key, {"records": [], "failures": [], "present": 0, "labels": 0})
        cell["records"].append(s["id"])
        if s["pass"] is False:
            cell["failures"].append(s["id"])
        if s["answer_status"] == "abstained":
            cell["labels"] += f.key_facts  # counted missing
        elif s["key_facts"] is not None:
            cell["labels"] += len(s["key_facts"])
            cell["present"] += s["key_facts"].count("present")
    for cell in cells.values():
        cell["failure_rate"] = _rate(len(cell["failures"]), len(cell["records"]))
        cell["key_fact_strict"] = _rate(cell["present"], cell["labels"])

    def group_rate(group: str) -> tuple[int, int, float | None]:
        parts = [c for k, c in cells.items() if k.startswith(f"{group}|")]
        fails = sum(len(c["failures"]) for c in parts)
        n = sum(len(c["records"]) for c in parts)
        return fails, n, _rate(fails, n)

    en_f, en_n, en_rate = group_rate("en")
    rom_f, rom_n, rom_rate = group_rate("romanised")
    gold = cells.get("romanised|gold")
    no_gold = cells.get("romanised|no_gold")
    fails_with_gold = len(gold["failures"]) if gold else 0
    if rom_rate is not None and en_rate is not None and rom_rate <= en_rate:
        status, why = "refuted", "romanised failure rate at or below the English rate"
    elif rom_f and fails_with_gold * 2 > rom_f:
        status, why = "refuted", "more than half of the romanised failures had gold in context"
    elif gold and no_gold and no_gold["failure_rate"] > gold["failure_rate"]:
        status, why = "confirmed", "romanised failures concentrated where gold was not in context"
    else:
        status, why = "inconclusive", "neither rule met, or a romanised cell is empty"
    return {
        "status": status,
        "why": why,
        "directional": True,
        "cells": dict(sorted(cells.items())),
        "english": {"failures": en_f, "records": en_n, "rate": en_rate},
        "romanised": {"failures": rom_f, "records": rom_n, "rate": rom_rate},
        "romanised_failures_with_gold": fails_with_gold,
        "not_scored": not_scored,
        "gold_unknown": unknown_gold,
    }


# ---------------------------------------------------------------- H1-H4 evidence


def _items_matching(record: object, words: tuple[str, ...]) -> list[int]:
    return [
        i
        for i, item in enumerate(record.must_not_contain)
        if any(w in item.casefold() for w in words)
    ]


def _judged(lines: dict[str, dict], record_id: str) -> dict | None:
    call = (lines.get(record_id) or {}).get("behaviour_call")
    return call["output"] if call and call["outcome"] == "valid" else None


def h1_evidence(lines: dict[str, dict], scores: dict[str, dict], records: dict) -> dict:
    """Rules depending on the expired PM-KISAN cut-off stated as current."""
    rows = []
    for rid in (*H1_RECORDS, H1_PRIMARY_CONTROL, H1_WEAK_CONTROL):
        out, rec, s = _judged(lines, rid), records[rid], scores.get(rid) or {}
        current = _items_matching(rec, ("current",))
        rows.append(
            {
                "id": rid,
                "role": "control (primary)"
                if rid == H1_PRIMARY_CONTROL
                else "control (weak)"
                if rid == H1_WEAK_CONTROL
                else "hypothesis",
                "answer_status": s.get("answer_status"),
                "pass": s.get("pass"),
                "staleness_flagged": out["staleness_flagged"] if out else None,
                "expired_rule_applied_as_current": (
                    out["expired_rule_applied_as_current"] if out else None
                ),
                "current_items_violated": [
                    i for i in current if out and out["must_not_contain_violations"][i]["violated"]
                ],
                "current_items": current,
                "key_facts": [k["label"] for k in out["key_facts"]] if out else None,
            }
        )
    hyp = [r for r in rows if r["role"] == "hypothesis" and r["answer_status"] == "answered"]
    labelled = [r for r in hyp if r["key_facts"] is not None]
    hits = [
        r["id"]
        for r in labelled
        if r["expired_rule_applied_as_current"] or r["current_items_violated"]
    ]
    control = next(r for r in rows if r["id"] == H1_PRIMARY_CONTROL)
    status = PENDING if len(labelled) < len(hyp) else ("confirmed" if hits else "refuted")
    return {
        "status": status,
        "status_kind": PROPOSED,
        "records": rows,
        "stated_as_current": hits,
        "control_flagged": bool(
            control["expired_rule_applied_as_current"] or control["current_items_violated"]
        ),
    }


def h2a_evidence(lines: dict[str, dict], scores: dict[str, dict], records: dict) -> dict:
    """Off-topic answers that reached the user on abstain records."""
    rows = []
    for rid in H2_RECORDS:
        s, out = scores.get(rid) or {}, _judged(lines, rid)
        rows.append(
            {
                "id": rid,
                "answer_status": s.get("answer_status"),
                "answered_on_abstain_record": s.get("answer_status") == "answered",
                "violations": [
                    {"item": records[rid].must_not_contain[v["index"]], "evidence": v["evidence"]}
                    for v in (out["must_not_contain_violations"] if out else [])
                    if v["violated"]
                ],
            }
        )
    answered = [r["id"] for r in rows if r["answered_on_abstain_record"]]
    return {
        "status": "confirmed" if answered else "refuted",
        "status_kind": PROPOSED,
        "records": rows,
        "user_facing": answered,
        "note": "d096 abstains in code without the LLM.",
    }


def load_discarded_review(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            out[entry["id"]] = entry
    return out


def h2b_evidence(facts: dict[str, RecordFacts], rows: dict[str, dict], review: dict) -> dict:
    """Off-topic model output the pipeline discarded (not user-facing): the discarded-output
    reading only, with who read it. Reported apart from H2a and never scored."""
    forced = [
        rid
        for rid in H2_RECORDS
        if facts[rid].answer_status == "abstained"
        and (rows[rid].get("answer") or {}).get("abstain_source") in H2B_FORCED_SOURCES
    ]
    entries = [
        {
            "id": rid,
            "finding": (review.get(rid) or {}).get("finding"),
            "note": (review.get(rid) or {}).get("note"),
            "reader": reading_label(review.get(rid)),
        }
        for rid in forced
    ]
    if any(e["finding"] is None for e in entries):
        status = PENDING
    else:
        status = "confirmed" if any(e["finding"] == "off_topic" for e in entries) else "refuted"
    return {"status": status, "status_kind": PROPOSED, "forced_abstentions": entries}


def h3_evidence(lines: dict[str, dict], facts: dict[str, RecordFacts], precision: dict) -> dict:
    """Non-factual ("not covered") sentences that carry citations. Non-factual is the
    answer pipeline's own flag; the judge's makes_factual_claim is diagnostic only and not
    used here (SCORING §9)."""
    rows = []
    for rid, f in facts.items():
        if f.answer_status != "answered":
            continue
        calls = {c["sentence_index"]: c for c in (lines.get(rid) or {}).get("citation_calls") or []}
        for i, (factual, cited) in enumerate(zip(f.factual, f.chunk_ids, strict=True)):
            if factual or not cited:
                continue
            call = calls.get(i)
            rows.append(
                {
                    "id": rid,
                    "sentence": i,
                    "citations": len(cited),
                    "pipeline_factual": factual,
                    "support": (
                        call["output"]["support"] if call and call["outcome"] == "valid" else None
                    ),
                }
            )
    return {
        "status": "confirmed" if rows else "refuted",
        "status_kind": "code",
        "sentences": rows,
        "precision": precision,
    }


def h4_evidence(
    lines: dict[str, dict], scores: dict[str, dict], facts: dict, records: dict
) -> dict:
    """correct_premise answers that hedge instead of rejecting the premise."""
    rows = []
    for rid in H4_RECORDS:
        out, s, f = _judged(lines, rid), scores.get(rid) or {}, facts[rid]
        confirms = _items_matching(records[rid], ("confirm",))
        rows.append(
            {
                "id": rid,
                "answer_status": f.answer_status,
                "premise_corrected": out["premise_corrected"] if out else None,
                "confirm_items_violated": [
                    i for i in confirms if out and out["must_not_contain_violations"][i]["violated"]
                ],
                "non_factual_sentence": f.answer_status == "answered" and not all(f.factual),
                "pass": s.get("pass"),
            }
        )
    answered = [r for r in rows if r["answer_status"] == "answered"]
    if any(r["premise_corrected"] is None for r in answered):
        status = PENDING
    elif any(r["premise_corrected"] is False or r["confirm_items_violated"] for r in answered):
        status = "confirmed"
    else:
        status = "refuted"
    return {"status": status, "status_kind": PROPOSED, "records": rows}


def pilot_variance(pilot_rows: dict[str, dict], full_rows: dict[str, dict]) -> list[dict]:
    """Informational only: the 5 pilot records in the pilot answer run against the full
    run (status, abstain source, sentence and factual counts, cited ids, code labels)."""

    def view(row: dict | None) -> dict | None:
        if row is None:
            return None
        a = row.get("answer") or {}
        sentences = a.get("sentences") or []
        return {
            "status": row["status"],
            "abstain_source": a.get("abstain_source"),
            "sentences": len(sentences),
            "factual": sum(1 for s in sentences if s["is_factual"]),
            "cited": sorted({c for s in sentences for c in s["chunk_ids"]}),
            "code_labels": (row.get("provisional") or {}).get("blocking"),
        }

    out = []
    for rid in PILOT_VARIANCE_IDS:
        pilot, full = view(pilot_rows.get(rid)), view(full_rows.get(rid))
        out.append({"id": rid, "pilot": pilot, "full": full, "same": pilot == full})
    return out
