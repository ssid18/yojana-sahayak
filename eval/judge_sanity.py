"""Pilot sanity report for a judge run: the pilot gates and the complete label table,
written into the judge run's own folder (sanity.json, sanity.md). Offline: no API call,
and the answer run is only read.

    uv run python -m eval.judge_sanity <JUDGE_RUN_ID> [--console FILE ...]

Gates (all must pass, and the table must be complete; exit 0 only then):
- no judge_error and no stopping HTTP 400: every selected record has a final line that is
  not a provider error;
- at most 3 retried calls in total (consistency, a field that must be null,
  json_validate_failed or any other reason);
- no finish_reason=length, and at most 3,500 completion tokens in any attempt;
- actual prompt + completion tokens within ±40% of the planned estimate for the calls
  made (prompt and completion are reported separately but do not gate);
- isolation: every logged input equals a fresh offline rebuild with the same sha256, and
  no uncited context chunk id, uncited gold chunk id, record note or discarded model
  output appears in any input; a citation input holds no other sentence's chunk id;
- redaction: no mask recorded in run.json, and no configured secret or credential
  pattern in the run folder or the given console captures (hits are reported by file
  and kind, never by value);
- every pure "not covered" sentence (it only says the documents do not cover something,
  and the pipeline marked it non-factual) gets a sentence type other than scheme_fact.

The table puts every judge label beside the answer sentence it applies to (record-level
labels apply to the whole answer), with the sentence type and the makes_factual_claim
value code derives from it; completeness is checked against the dataset and the
answer run, then again on the rendered table.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from app.config import get_settings
from eval.dataset import authorize_split
from eval.judge_input import (
    behaviour_messages,
    build_view,
    citation_messages,
    load_prompt,
    messages_sha256,
)
from eval.judge_schema import FACTUAL_SENTENCE_TYPE, OPTIONAL_FIELDS, makes_factual_claim
from eval.run_eval import REPORTS_DIR, RUN_ID, RunError, load_results, say
from eval.run_judge import (
    INPUTS,
    JUDGMENTS,
    _load_judge_run,
    applicable_for,
    has_judge_error,
    load_answer_run,
    load_chunks,
    load_dataset,
)

SANITY_JSON, SANITY_MD = "sanity.json", "sanity.md"
MAX_RETRIES = 3
MAX_COMPLETION = 3500
TOKEN_TOLERANCE = 0.40
# The full-run estimate made before the pilot: about 145K prompt and 62K completion
# tokens over 77 behaviour calls, about 235K and 80K over 179 citation calls.
PLANNED_PER_CALL = {
    "behaviour": {"prompt": 145_000 / 77, "completion": 62_000 / 77},
    "citation": {"prompt": 235_000 / 179, "completion": 80_000 / 179},
}
NOT_COVERED = re.compile(
    r"\b(?:do|does|did)\s+not\s+"
    r"(?:cover|contain|mention|specify|include|address|provide|establish)\b"
    r"|\bnot\s+covered\b",
    re.IGNORECASE,
)
SOURCE_WORDS = re.compile(
    r"\b(?:documents?|sources?|guidelines|passages?|information)\b", re.IGNORECASE
)
MIXED = re.compile(r";|\b(?:but|however|although|though|whereas|while)\b", re.IGNORECASE)
CREDENTIALS = {
    "groq_key_pattern": re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    "bearer_header": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    "authorization_header": re.compile(r"\bauthorization\s*[:=]", re.IGNORECASE),
    "organization_id": re.compile(r"\borg_[A-Za-z0-9]{8,}"),
}


def pure_not_covered(text: str, pipeline_factual: bool) -> bool:
    """The sentence only says the documents do not cover something: no other clause, and
    the pipeline marked it non-factual."""
    body = text.split(":", 1)[1] if re.match(r"^[^:]{1,40}:", text) else text
    return (
        not pipeline_factual
        and bool(NOT_COVERED.search(body))
        and bool(SOURCE_WORDS.search(body))
        and not MIXED.search(body)
    )


def _calls(line: dict) -> list[tuple[str, dict]]:
    if line.get("status") != "judged":
        return []
    return [("behaviour", line["behaviour_call"])] + [
        ("citation", c) for c in line["citation_calls"]
    ]


def _retry_kind(first: dict) -> str:
    if first.get("error_code") == "json_validate_failed":
        return "json_validate_failed"
    if first.get("consistency"):
        return "consistency"
    if any("does not apply" in p or "must be not_applicable" in p for p in first["problems"]):
        return "null_field"
    return "other"


# ---------------------------------------------------------------- gates


def gate_errors(run: dict, selection: list[str], lines: dict[str, dict]) -> dict:
    judge_errors = sorted(i for i in selection if i in lines and has_judge_error(lines[i]))
    error_lines = sorted(i for i in selection if (lines.get(i) or {}).get("status") == "error")
    missing = sorted(i for i in selection if i not in lines)
    stopping_400 = sorted(
        i for i in error_lines if (lines[i].get("error") or {}).get("http_status") == 400
    )
    return {
        "passed": not (judge_errors or error_lines or missing or stopping_400),
        "judge_error_records": judge_errors,
        "provider_error_records": error_lines,
        "http_400_records": stopping_400,
        "error_codes": sorted(
            {(lines[i].get("error") or {}).get("error_code") or "none" for i in error_lines}
        ),
        "records_without_a_line": missing,
        "run_status": run.get("status"),
        "status_reason": run.get("status_reason"),
    }


def gate_retries(lines: dict[str, dict]) -> dict:
    kinds = {"consistency": 0, "null_field": 0, "json_validate_failed": 0, "other": 0}
    retried = []
    for rid, line in lines.items():
        for kind, call in _calls(line):
            if len(call["attempts"]) > 1:
                why = _retry_kind(call["attempts"][0])
                kinds[why] += 1
                retried.append(
                    {
                        "id": rid,
                        "call": kind,
                        "sentence_index": call.get("sentence_index"),
                        "kind": why,
                        "problems": call["attempts"][0]["problems"],
                        "outcome": call["outcome"],
                    }
                )
    total = sum(kinds.values())
    return {"passed": total <= MAX_RETRIES, "total": total, "limit": MAX_RETRIES} | {
        "by_kind": kinds,
        "retried_calls": retried,
    }


def gate_completion(lines: dict[str, dict]) -> dict:
    by_type: dict[str, dict] = {}
    for kind in ("behaviour", "citation"):
        attempts = [
            a
            for line in lines.values()
            for k, c in _calls(line)
            if k == kind
            for a in c["attempts"]
        ]
        tokens = [a["completion_tokens"] for a in attempts if a["completion_tokens"] is not None]
        by_type[kind] = {
            "attempts": len(attempts),
            "max": max(tokens) if tokens else None,
            "finish_length": sum(1 for a in attempts if a.get("finish_reason") == "length"),
        }
    worst = max((x["max"] or 0) for x in by_type.values())
    length = sum(x["finish_length"] for x in by_type.values())
    return {
        "passed": length == 0 and worst <= MAX_COMPLETION,
        "finish_length": length,
        "max_completion_tokens": worst,
        "limit": MAX_COMPLETION,
        "by_type": by_type,
    }


def gate_tokens(lines: dict[str, dict]) -> dict:
    by_type, totals = {}, {"estimated": 0.0, "actual": 0}
    for kind in ("behaviour", "citation"):
        calls = [c for line in lines.values() for k, c in _calls(line) if k == kind]
        attempts = [a for c in calls for a in c["attempts"]]
        row: dict = {"calls": len(calls), "attempts": len(attempts)}
        for part in ("prompt", "completion"):
            estimated = len(calls) * PLANNED_PER_CALL[kind][part]
            actual = sum(a[f"{part}_tokens"] or 0 for a in attempts)
            row[part] = {
                "estimated": round(estimated),
                "actual": actual,
                "deviation": round(actual / estimated - 1, 4) if estimated else None,
            }
            totals["estimated"] += estimated
            totals["actual"] += actual
        by_type[kind] = row
    est, act = totals["estimated"], totals["actual"]
    deviation = round(act / est - 1, 4) if est else None
    return {
        "passed": deviation is not None and abs(deviation) <= TOKEN_TOLERANCE,
        "combined": {"estimated": round(est), "actual": act, "deviation": deviation},
        "tolerance": TOKEN_TOLERANCE,
        "by_type": by_type,
        "basis": "planned tokens per call x calls made; actual over every attempt",
    }


def pacer_estimates(lines: dict[str, dict]) -> dict:
    """The pacer's own prompt estimate (characters / 3) against the real prompt count;
    informational only."""
    pairs = [
        (c["estimated_prompt_tokens"], c["prompt_tokens"])
        for line in lines.values()
        for c in (line.get("pacing") or {}).get("calls", [])
        if c.get("prompt_tokens")
    ]
    ratios = [a / e for e, a in pairs]
    return {
        "calls": len(pairs),
        "estimated": sum(e for e, _ in pairs),
        "actual": sum(a for _, a in pairs),
        "ratio_min": round(min(ratios), 3) if ratios else None,
        "ratio_max": round(max(ratios), 3) if ratios else None,
        "underestimated_calls": sum(1 for e, a in pairs if a > e),
    }


def gate_isolation(run_dir: Path, answer: object, records: dict, load: object) -> dict:
    prompts = {call: load_prompt(call) for call in ("behaviour", "citation")}
    entries = [
        json.loads(x) for x in (run_dir / INPUTS).read_text(encoding="utf-8").splitlines() if x
    ]
    mismatched, bad_sha, leaks, foreign = [], [], [], []
    for e in entries:
        rid, call, index = e["id"], e["call"], e["sentence_index"]
        row, record = answer.rows[rid], records[rid]
        view = build_view(record, row["answer"], applicable_for(row))
        rebuilt = (
            behaviour_messages(view, prompts["behaviour"])
            if call == "behaviour"
            else citation_messages(view, index, load, prompts["citation"])
        )
        where = f"{rid} {call}" + ("" if index is None else f" s{index}")
        if rebuilt != e["messages"]:
            mismatched.append(where)
        if messages_sha256(e["messages"]) != e["sha256"]:
            bad_sha.append(where)
        sentences = row["answer"]["sentences"]
        cited = {c for s in sentences for c in s["chunk_ids"]}
        forbidden = [c for c in row.get("context") or [] if c not in cited]
        forbidden += [g for g in record.gold_chunk_ids if g not in cited]
        if record.notes.strip():
            forbidden.append(record.notes.strip())
        final = {s["text"] for s in sentences}
        for p in (row.get("pacing") or {}).get("calls", []):
            for s in (p.get("discarded_model_output") or {}).get("sentences") or []:
                if s.get("text") and s["text"] not in final:
                    forbidden.append(s["text"])
        text = json.dumps(e["messages"], ensure_ascii=False)
        leaks += [where for f in forbidden if f and f in text]
        if call == "citation":
            own = set(sentences[index]["chunk_ids"])
            others = (cited | set(row.get("context") or [])) - own
            foreign += [where for o in sorted(others) if o in text]
    return {
        "passed": not (mismatched or bad_sha or leaks or foreign) and bool(entries),
        "inputs": len(entries),
        "rebuilt_identical": len(entries) - len(mismatched),
        "mismatched": mismatched,
        "sha256_mismatches": bad_sha,
        "leaks": sorted(set(leaks)),
        "other_chunk_ids_in_citation_inputs": sorted(set(foreign)),
    }


def gate_redaction(run: dict, files: list[Path], secrets: list[str]) -> dict:
    masks = {name: sum(counts.values()) for name, counts in (run.get("redaction") or {}).items()}
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        hits += [{"file": path.name, "kind": "configured_secret"} for s in secrets if s in text]
        hits += [
            {"file": path.name, "kind": kind}
            for kind, pattern in CREDENTIALS.items()
            if pattern.search(text)
        ]
    return {
        "passed": not hits and not any(masks.values()),
        "masks": masks,
        "files_scanned": sorted(p.name for p in files),
        "hits": hits,
    }


def gate_not_covered(answer: object, lines: dict[str, dict]) -> dict:
    pure, wrong, review = [], [], []
    for rid, line in lines.items():
        if line.get("status") != "judged" or line["behaviour_call"]["outcome"] != "valid":
            continue
        labels = {s["index"]: s for s in line["behaviour_call"]["output"]["sentences"]}
        for i, s in enumerate(answer.rows[rid]["answer"]["sentences"]):
            label = labels.get(i)
            where = {
                "id": rid,
                "sentence_index": i,
                "text": s["text"],
                "sentence_type": label["sentence_type"] if label else None,
                "makes_factual_claim": makes_factual_claim(label) if label else None,
            }
            if pure_not_covered(s["text"], s["is_factual"]):
                pure.append(where)
                if where["sentence_type"] in (None, FACTUAL_SENTENCE_TYPE):
                    wrong.append(where)
            elif NOT_COVERED.search(s["text"]):
                review.append(where | {"pipeline_factual": s["is_factual"]})
    return {
        "passed": not wrong,
        "pure": pure,
        "mislabelled": wrong,
        "not_pure_mentions": review,
    }


# ---------------------------------------------------------------- table


def _cell(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _shown(sentence: dict) -> str:
    marks = "".join(f"[{n}]" for n in sentence.get("citation_numbers") or [])
    return f"{sentence['text']} {marks}".rstrip()


def record_table(rid: str, line: dict | None, row: dict, record: object) -> tuple[list[str], dict]:
    """The rendered rows for one record and the counts they must have."""
    sentences = row["answer"]["sentences"] if row.get("answer") else []
    applicable = applicable_for(row) if row["status"] == "answered" else ()
    status = (line or {}).get("status", "no line")
    out = [
        f"### {rid} · {row['expected_behaviour']} · {record.language} · {status}",
        "",
        f"Question: {_cell(record.question)}",
        "",
    ]
    expected = {"S": 0, "KF": 0, "MNC": 0}
    if status != "judged":
        out += [f"No judge labels ({status}).", ""]
        return out, expected
    b = line["behaviour_call"]
    o = b["output"] or {}
    by_index = {s["index"]: s for s in o.get("sentences") or []}
    cites = {c["sentence_index"]: c for c in line["citation_calls"]}
    stated: dict[int, list[str]] = {}
    for kf in o.get("key_facts") or []:
        for i in kf["sentences"]:
            stated.setdefault(i, []).append(f"KF{kf['index']} {kf['label']}")
    shown_notices = [n["text"] for n in row["answer"].get("notices") or []]
    out += [
        f"Behaviour call: {b['outcome']} ({len(b['attempts'])} attempt(s)) · applicable "
        f"optional fields: {', '.join(applicable) or '(none)'}",
        f"Source notices shown: {len(shown_notices)}",
        "",
        "| Row | Answer sentence (as shown) | Pipeline factual | Not covered (pure) "
        "| Sentence type | makes_factual_claim (derived) | Key facts stated "
        "| Sentence support | Pair support | Citation attempts |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(sentences):
        c = cites.get(i)
        if c is None:
            support, pairs, tries = "not cited", "", ""
        elif c["output"] is None:
            support, pairs, tries = c["outcome"], "", str(len(c["attempts"]))
        else:
            support = c["output"]["support"]
            pairs = ", ".join(f"{p['chunk_id']}: {p['support']}" for p in c["output"]["citations"])
            tries = str(len(c["attempts"]))
        label = by_index.get(i)
        kind = label["sentence_type"] if label else "missing"
        derived = _cell(makes_factual_claim(label)) if label else "missing"
        out.append(
            f"| S{i} | {_cell(_shown(s))} | {_cell(s['is_factual'])} | "
            f"{'yes' if pure_not_covered(s['text'], s['is_factual']) else ''} | "
            f"{kind} | {derived} | {_cell('; '.join(stated.get(i, [])))} | "
            f"{_cell(support)} | {_cell(pairs)} | {tries} |"
        )
    expected["S"] = len(sentences)
    out += ["", "| Row | Expected key fact | Label | Sentences |", "|---|---|---|---|"]
    facts = {kf["index"]: kf for kf in o.get("key_facts") or []}
    for i, fact in enumerate(record.expected_key_facts):
        kf = facts.get(i)
        label = kf["label"] if kf else "missing label"
        where = ", ".join(f"S{x}" for x in kf["sentences"]) if kf else ""
        out.append(f"| KF{i} | {_cell(fact)} | {label} | {where} |")
    if not record.expected_key_facts:
        out.append("| – | (no expected key facts) | | |")
    expected["KF"] = len(record.expected_key_facts)
    out += ["", "| Row | Must-not-contain item | Violated | Evidence |", "|---|---|---|---|"]
    items = {m["index"]: m for m in o.get("must_not_contain_violations") or []}
    for i, item in enumerate(record.must_not_contain):
        m = items.get(i)
        violated = _cell(m["violated"]) if m else "missing label"
        out.append(f"| MNC{i} | {_cell(item)} | {violated} | {_cell(m['evidence'] if m else '')} |")
    if not record.must_not_contain:
        out.append("| – | (no must-not-contain items) | | |")
    expected["MNC"] = len(record.must_not_contain)
    record_level = " · ".join(f"{f}: {_cell(o.get(f))}" for f in OPTIONAL_FIELDS)
    out += [
        "",
        f"Whole answer: {record_level} · abstention_classification: "
        f"{_cell(o.get('abstention_classification'))}",
        f"Reason: {_cell(o.get('reason'))}",
        "",
    ]
    return out, expected


def completeness(
    selection: list[str], lines: dict[str, dict], answer: object, records: dict
) -> list[str]:
    """Every label the judge owes, checked against the dataset and the answer run."""
    problems = []
    for rid in selection:
        row, line = answer.rows[rid], lines.get(rid)
        if row["status"] != "answered":
            if (line or {}).get("status") != "code_decided":
                problems.append(f"{rid}: expected a code_decided line")
            continue
        if (line or {}).get("status") != "judged":
            problems.append(f"{rid}: not judged ({(line or {}).get('status', 'no line')})")
            continue
        sentences = row["answer"]["sentences"]
        o = line["behaviour_call"]["output"]
        if o is None:
            problems.append(f"{rid}: behaviour call {line['behaviour_call']['outcome']}")
        else:
            record = records[rid]
            for name, got, n in (
                ("key facts", [k["index"] for k in o["key_facts"]], len(record.expected_key_facts)),
                (
                    "must-not-contain",
                    [m["index"] for m in o["must_not_contain_violations"]],
                    len(record.must_not_contain),
                ),
                ("sentences", [s["index"] for s in o["sentences"]], len(sentences)),
            ):
                if sorted(got) != list(range(n)):
                    problems.append(f"{rid}: {name} labels {sorted(got)} != 0..{n - 1}")
        cited = [i for i, s in enumerate(sentences) if s["chunk_ids"]]
        got = [c["sentence_index"] for c in line["citation_calls"]]
        if got != cited:
            problems.append(f"{rid}: citation calls for {got}, cited sentences {cited}")
        for c in line["citation_calls"]:
            if c["output"] is None:
                problems.append(f"{rid} s{c['sentence_index']}: citation call {c['outcome']}")
                continue
            pairs = sorted(p["chunk_id"] for p in c["output"]["citations"])
            if pairs != sorted(sentences[c["sentence_index"]]["chunk_ids"]):
                problems.append(f"{rid} s{c['sentence_index']}: pair labels {pairs}")
    return problems


def render_check(text: str, expected: dict[str, dict]) -> list[str]:
    """Counts the rows actually rendered per record against the counts owed."""
    problems = []
    sections = re.split(r"^### ", text, flags=re.MULTILINE)[1:]
    seen = {s.split(" ", 1)[0]: s for s in sections}
    for rid, counts in expected.items():
        section = seen.get(rid)
        if section is None:
            problems.append(f"{rid}: no section in the table")
            continue
        for tag, n in counts.items():
            rows = len(re.findall(rf"^\| {tag}[0-9]+ \|", section, flags=re.MULTILINE))
            if rows != n:
                problems.append(f"{rid}: {rows} {tag} rows rendered, {n} expected")
    return problems


# ---------------------------------------------------------------- report


def build(
    run_dir: Path,
    run: dict,
    answer: object,
    records: dict,
    load: object,
    secrets: list[str],
    console: list[Path],
) -> tuple[dict, str]:
    selection = run["fingerprint"]["selection"]
    lines, _, _ = load_results(run_dir / JUDGMENTS)
    scanned = sorted(
        p for p in run_dir.iterdir() if p.is_file() and p.name not in (SANITY_JSON, SANITY_MD)
    )
    gates = {
        "no_judge_error_or_stopping_400": gate_errors(run, selection, lines),
        "retries": gate_retries(lines),
        "completion_tokens": gate_completion(lines),
        "tokens_vs_estimate": gate_tokens(lines),
        "isolation": gate_isolation(run_dir, answer, records, load),
        "redaction": gate_redaction(run, scanned + list(console), secrets),
        "not_covered_sentences": gate_not_covered(answer, lines),
    }
    body, expected = [], {}
    for rid in selection:
        rows, counts = record_table(rid, lines.get(rid), answer.rows[rid], records[rid])
        body += rows
        expected[rid] = counts
    problems = completeness(selection, lines, answer, records)
    table = "\n".join(body)
    problems += render_check(table, expected)
    complete = {"passed": not problems, "problems": problems, "records": len(selection)}
    report = {
        "judge_run_id": run["run_id"],
        "answer_run_id": run["fingerprint"]["answer_run"]["run_id"],
        "fingerprint_sha256": run.get("fingerprint_sha256"),
        "passed": all(g["passed"] for g in gates.values()) and complete["passed"],
        "gates": gates,
        "table_complete": complete,
        "pacer_prompt_estimate": pacer_estimates(lines),
    }
    return report, render(report, table)


def render(report: dict, table: str) -> str:
    g = report["gates"]
    t = g["tokens_vs_estimate"]
    out = [
        f"# Pilot sanity report: {report['judge_run_id']}",
        "",
        f"Answer run: {report['answer_run_id']} · overall: "
        f"**{'PASSED' if report['passed'] else 'FAILED'}**",
        "",
        "## Gates",
        "",
        "| Gate | Result | Detail |",
        "|---|---|---|",
    ]
    e = g["no_judge_error_or_stopping_400"]
    r = g["retries"]
    c = g["completion_tokens"]
    i = g["isolation"]
    red = g["redaction"]
    nc = g["not_covered_sentences"]
    details = {
        "no_judge_error_or_stopping_400": (
            f"judge_error records {len(e['judge_error_records'])}; provider error records "
            f"{len(e['provider_error_records'])} (HTTP 400: {len(e['http_400_records'])}; codes "
            f"{', '.join(e['error_codes']) or 'none'}); run status {e['run_status']}"
        ),
        "retries": (
            f"{r['total']} (limit {r['limit']}): "
            + ", ".join(f"{k} {v}" for k, v in r["by_kind"].items())
        ),
        "completion_tokens": (
            f"max {c['max_completion_tokens']} (limit {c['limit']}); finish=length "
            f"{c['finish_length']}"
        ),
        "tokens_vs_estimate": (
            f"actual {t['combined']['actual']} vs estimated {t['combined']['estimated']}: "
            f"{t['combined']['deviation']:+.1%} (limit ±{t['tolerance']:.0%})"
            if t["combined"]["deviation"] is not None
            else "no calls"
        ),
        "isolation": (
            f"{i['rebuilt_identical']}/{i['inputs']} inputs identical to a rebuild; sha256 "
            f"mismatches {len(i['sha256_mismatches'])}; leaks {len(i['leaks'])}; other chunk "
            f"ids in citation inputs {len(i['other_chunk_ids_in_citation_inputs'])}"
        ),
        "redaction": (
            f"masks {sum(red['masks'].values())}; {len(red['files_scanned'])} files scanned; "
            f"hits {len(red['hits'])}"
        ),
        "not_covered_sentences": (f"{len(nc['pure'])} pure; mislabelled {len(nc['mislabelled'])}"),
    }
    for name, gate in g.items():
        out.append(f"| {name} | {'pass' if gate['passed'] else 'FAIL'} | {_cell(details[name])} |")
    tc = report["table_complete"]
    detail = "; ".join(tc["problems"]) or f"every label present for {tc['records']} records"
    out.append(f"| table_complete | {'pass' if tc['passed'] else 'FAIL'} | {_cell(detail)} |")
    out += ["", "## Tokens against the estimate", ""]
    out += [
        "| Call type | Calls | Attempts | Prompt est. | Prompt actual | Prompt dev. "
        "| Completion est. | Completion actual | Completion dev. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, x in t["by_type"].items():
        p, q = x["prompt"], x["completion"]
        out.append(
            f"| {kind} | {x['calls']} | {x['attempts']} | {p['estimated']} | {p['actual']} | "
            f"{_pct(p['deviation'])} | {q['estimated']} | {q['actual']} | {_pct(q['deviation'])} |"
        )
    pe = report["pacer_prompt_estimate"]
    out += [
        "",
        f"Pacer prompt estimate (characters / 3, informational): {pe['calls']} calls, "
        f"estimated {pe['estimated']}, actual {pe['actual']}, actual/estimate "
        f"{pe['ratio_min']}–{pe['ratio_max']}, underestimated calls {pe['underestimated_calls']}",
        "",
        "## Retries",
        "",
    ]
    out += [
        f"- {x['id']} {x['call']}"
        + ("" if x["sentence_index"] is None else f" s{x['sentence_index']}")
        + f": {x['kind']} → {x['outcome']} ({_cell('; '.join(x['problems']))})"
        for x in r["retried_calls"]
    ] or ["- none"]
    out += ["", "## Not-covered sentences", ""]
    out += [
        f"- pure: {x['id']} S{x['sentence_index']} sentence_type={_cell(x['sentence_type'])} "
        f"(makes_factual_claim={_cell(x['makes_factual_claim'])}): "
        f"{_cell(x['text'])}"
        for x in nc["pure"]
    ] or ["- pure: none"]
    out += [
        f"- mentions, not pure (stay factual if they state scheme content): {x['id']} "
        f"S{x['sentence_index']} sentence_type={_cell(x['sentence_type'])}, pipeline factual "
        f"{_cell(x['pipeline_factual'])}: {_cell(x['text'])}"
        for x in nc["not_pure_mentions"]
    ]
    out += ["", "## Labels beside the answer sentences", "", table]
    return "\n".join(out).rstrip() + "\n"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1%}"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("judge_run", metavar="JUDGE_RUN_ID")
    parser.add_argument("--file", type=Path, help="dev dataset (default eval/dev.jsonl)")
    parser.add_argument("--out", type=Path, help="parent folder of the runs (default eval/reports)")
    parser.add_argument(
        "--console", type=Path, nargs="*", default=[], help="console captures to scan"
    )
    args = parser.parse_args(argv)
    if not RUN_ID.fullmatch(args.judge_run):
        parser.error(f"not a run id: {args.judge_run!r}")
    try:
        dataset_path = authorize_split("dev", args.file)
    except ValueError as exc:
        parser.error(str(exc))
    out_root = args.out or REPORTS_DIR
    settings = get_settings()
    try:
        run_dir, run = _load_judge_run(out_root, args.judge_run)
        answer = load_answer_run(out_root, run["fingerprint"]["answer_run"]["run_id"])
        if answer.files != run["fingerprint"]["answer_run"]["files"]:
            raise RunError("the answer run's files differ from the ones this judge run used")
        records = load_dataset(dataset_path, answer.run["fingerprint"]["dataset_sha256"])
        load = load_chunks(settings, answer.run)
        report, text = build(
            run_dir, run, answer, records, load, settings.secret_values(), args.console
        )
    except RunError as exc:
        say(f"Error: {exc}")
        return 1
    (run_dir / SANITY_JSON).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (run_dir / SANITY_MD).write_text(text, encoding="utf-8", newline="\n")
    for name, gate in report["gates"].items():
        say(f"{'pass' if gate['passed'] else 'FAIL'}  {name}")
    say(f"{'pass' if report['table_complete']['passed'] else 'FAIL'}  table_complete")
    say(f"Sanity report: {run_dir / SANITY_MD} ({'PASSED' if report['passed'] else 'FAILED'})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
