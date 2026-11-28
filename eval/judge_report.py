"""The judge run's summary (summary.json, summary.md): rebuilt from judgments.jsonl, the
answer run's results (read-only), the dataset and, when present, the locked human labels
and the reading of discarded output. No timestamps, so a rebuild reproduces the same
bytes.

Sections: reliability status, behaviour pass (overall, by behaviour / language / scheme,
code-decided vs judged; follow_up separately), the secondary strict pass, key-fact
accuracy, citation precision, must_not_contain, judge errors, operational figures per
call type, human agreement, the targeted staleness check, self-consistency (repeat runs),
and the evidence for each pre-registered hypothesis.

Until a run's human-agreement status is "reliable", every judge-based section and
hypothesis status carries the label "LLM judge only, not human-validated".
"""

from pathlib import Path

from eval.human_labels import (
    DISCARDED_REVIEW,
    VALIDATION_DEFERRED,
    entry_items,
    labels_dir,
    locked_labels,
    reading_label,
)
from eval.hypotheses import (
    DISCARDED_FINDINGS,
    DISCARDED_REVIEW_IDS,
    JUDGE_DEPENDENCE,
    h1_evidence,
    h2a_evidence,
    h2b_evidence,
    h3_evidence,
    h4_evidence,
    h5_verdict,
    h6_verdict,
    load_discarded_review,
    pilot_variance,
    preregistered,
)
from eval.judge_scoring import (
    FOLLOW_UP,
    LABEL_TYPES,
    MIN_N,
    REQUIRED_TYPES,
    STATUS_RELIABLE,
    SUPPLEMENTARY_TYPES,
    VALID,
    RecordFacts,
    agreement_status,
    behaviour_pass,
    citation_precision,
    compare,
    grouped,
    headline,
    judge_error_rates,
    key_fact_accuracy,
    label_items,
    merge_items,
    must_not_contain_rates,
    pass_rate,
    score_record,
)
from eval.metrics import operational_all_attempts, percentile

PILOT_ANSWER_RUN = "20261107T101604Z_dev_full"
TARGETED_H1 = ("d001", "d002", "d004", "d009", "d021", "d025", "d003", "d005")
JUDGE_ONLY = "LLM judge only, not human-validated"
HUMAN_VALIDATED = "human-validated"
DEPENDENCE_TEXT = {
    "judge": "Status rests on LLM judge labels",
    "code": "Status decided by code; judge labels appear only as evidence",
    "reading": "Status rests on the discarded-output reading; no judge label",
    "none": "Status uses no judge label",
}


def judge_items(line: dict | None) -> dict:
    """Comparable items from a judgments line (valid calls only)."""
    if line is None:
        return label_items("", None, {})
    call = line.get("behaviour_call")
    behaviour = call["output"] if call and call["outcome"] == VALID else None
    citations = {
        c["sentence_index"]: c["output"] if c["outcome"] == VALID else None
        for c in line.get("citation_calls") or []
    }
    return label_items(line["id"], behaviour, citations)


def human_line(entry: dict, facts: RecordFacts) -> dict:
    """A judgments-shaped line from human labels, for the derived behaviour pass."""
    citations = entry.get("citations") or {}
    return {
        "id": entry["id"],
        "behaviour_call": {"outcome": VALID, "output": entry["behaviour"]},
        "citation_calls": [
            {
                "sentence_index": i,
                "chunk_ids": list(facts.chunk_ids[i]),
                "outcome": VALID,
                "output": citations[str(i)],
            }
            for i in range(len(facts.chunk_ids))
            if facts.chunk_ids[i] and str(i) in citations
        ],
    }


def agreement_block(
    ids: list[str], human: dict[str, dict], latest: dict[str, dict], facts: dict
) -> dict:
    """Human against judge on `ids`: per-type counts, status inputs and the derived
    behaviour pass (reported, never in the status)."""
    labelled = [i for i in ids if i in human]
    h_items = merge_items(entry_items(human[i]) for i in labelled)
    j_items = merge_items(judge_items(latest.get(i)) for i in labelled)
    excluded = {t: [list(k) for k in h_items[t].keys() - j_items[t].keys()] for t in LABEL_TYPES}
    per_type = compare(h_items, j_items, excluded)
    derived_a = derived_n = 0
    for i in labelled:
        judge = behaviour_pass(facts[i], latest.get(i))["pass"]
        person = behaviour_pass(facts[i], human_line(human[i], facts[i]))["pass"]
        if judge is not None and person is not None:
            derived_n += 1
            derived_a += judge == person
    return {
        "ids": ids,
        "labelled": labelled,
        "unlabelled": [i for i in ids if i not in human],
        "per_type": per_type,
        "behaviour_pass_derived": {"a": derived_a, "n": derived_n},
    }


def max_n(
    records: dict, facts: dict[str, RecordFacts], rows: dict[str, dict], selection: list[str]
) -> dict:
    """Largest possible n per supplementary type in the dev set, and in this run."""
    answered = [facts[i] for i in selection if facts[i].answer_status == "answered"]
    e1 = sum(
        1
        for f in answered
        if rows[f.id]["answer"]["notices"] or f.behaviour == "answer_with_staleness"
    )
    by_b = lambda b: sum(1 for r in records.values() if r.expected_behaviour == b)  # noqa: E731
    run_b = lambda b: sum(1 for f in answered if f.behaviour == b)  # noqa: E731
    return {
        "must_not_contain": {
            "dev": sum(len(r.must_not_contain) for r in records.values()),
            "run": sum(f.must_not_contain for f in answered),
        },
        "expired_rule_applied_as_current": {"dev": "depends on the notices shown", "run": e1},
        "premise_corrected": {"dev": by_b("correct_premise"), "run": run_b("correct_premise")},
        "per_scheme_separated": {"dev": by_b("per_scheme"), "run": run_b("per_scheme")},
        "staleness_flagged": {
            "dev": by_b("answer_with_staleness"),
            "run": run_b("answer_with_staleness"),
        },
        "abstention_classification": {
            "dev": "depends on the run (answered, no factual sentence)",
            "run": sum(1 for f in answered if not any(f.factual)),
        },
    }


def call_stats(lines: list[dict]) -> dict:
    """Per call type, over every attempt of the final lines: completion-token max / p95,
    finish_reason=length, retries and consistency retries."""
    out = {}
    for kind in ("behaviour", "citation"):
        if kind == "behaviour":
            calls = [line["behaviour_call"] for line in lines if line.get("behaviour_call")]
        else:
            calls = [c for line in lines for c in line.get("citation_calls") or []]
        attempts = [a for c in calls for a in c["attempts"]]
        # an attempt the provider rejected (json_validate_failed) has no token counts
        completion = [
            a["completion_tokens"] for a in attempts if a["completion_tokens"] is not None
        ]
        out[kind] = {
            "calls": len(calls),
            "attempts": len(attempts),
            "completion_max": max(completion) if completion else None,
            "completion_p95": percentile(completion, 95) if completion else None,
            "prompt_total": sum(a["prompt_tokens"] or 0 for a in attempts),
            "completion_total": sum(completion),
            "finish_length": sum(1 for a in attempts if a.get("finish_reason") == "length"),
        }
    return out


def build_summary(
    run: dict,
    lines: list[dict],
    answer_rows: dict[str, dict],
    records: dict,
    reports_root: Path,
    *,
    spot: dict,
    answer_spot_ids: list[str] | None = None,
    original_lines: list[dict] | None = None,
    pilot_rows: dict[str, dict] | None = None,
) -> dict:
    """`spot`: the judge run's spot_check.json; `answer_spot_ids`: the answer run's
    sampled ids; `original_lines`: the judged run a repeat pass is compared with;
    `pilot_rows`: the pilot answer run's rows, for the informational variance check."""
    selection = run["fingerprint"]["selection"]
    latest = {line["id"]: line for line in lines}
    final = [latest[i] for i in selection if i in latest]
    facts = {i: RecordFacts.from_row(answer_rows[i], records[i]) for i in selection}
    done = [line for line in final if line["status"] != "error"]
    scores = [score_record(facts[line["id"]], line) for line in done]
    by_id = {s["id"]: s for s in scores}
    ready = [s for s in scores if s["record_status"] == "ready"]
    population = headline(scores)
    follow = [s for s in ready if s["behaviour"] == FOLLOW_UP and s["answer_status"] != "error"]

    summary: dict = {
        "run_id": run["run_id"],
        "pass_type": run["fingerprint"]["pass_type"],
        "answer_run_id": run["fingerprint"]["answer_run"]["run_id"],
        "status": run["status"],
        "status_reason": run.get("status_reason"),
        "records": {
            "selected": len(selection),
            "completed": len(done),
            "errors": [line["id"] for line in final if line["status"] == "error"],
            "missing": [i for i in selection if i not in latest],
            "judged": sum(1 for line in done if line.get("behaviour_call")),
            "decided_by_code_only": sum(1 for line in done if not line.get("behaviour_call")),
        },
        "behaviour_pass": {
            "population": "ready, non-error records excluding follow_up",
            "overall": pass_rate(population),
            "by_decider": grouped(population, lambda s: [s["decided_by"]], pass_rate),
            "by_behaviour": grouped(population, lambda s: [s["behaviour"]], pass_rate),
            "by_language": grouped(population, lambda s: [s["language"]], pass_rate),
            "by_scheme": grouped(population, lambda s: s["schemes"], pass_rate),
            "follow_up": pass_rate(follow),
        },
        "strict_pass": {
            "overall": pass_rate(population, "strict_pass"),
            "by_behaviour": grouped(
                population, lambda s: [s["behaviour"]], lambda g: pass_rate(g, "strict_pass")
            ),
        },
        "key_facts": {
            "headline": key_fact_accuracy(population, facts),
            "follow_up": key_fact_accuracy(follow, facts),
        },
        "citation_precision": citation_precision(ready),
        "must_not_contain": must_not_contain_rates(ready),
        "judge_errors": judge_error_rates(done),
        "operational": {
            "calls": call_stats(done),
            "all_attempts": operational_all_attempts(lines, run.get("segments")),
        },
    }

    # human agreement (§6 sample + judge errors), targeted check, self-consistency
    errors = summary["judge_errors"]["records"]["with_judge_error"]
    sample = [i for i in selection if i in set(spot.get("sample", [])) | set(errors)]
    labels = locked_labels(reports_root, run["run_id"])
    if labels is None:
        block = agreement_block(sample, {}, latest, facts)
    else:
        block = agreement_block(sample, labels["sample"], latest, facts)
    status = agreement_status(block["per_type"], labelled=bool(block["labelled"]))
    summary["agreement"] = {
        **block,
        **status,
        "locked": labels is not None,
        "required_types": list(REQUIRED_TYPES),
        "supplementary_types": list(SUPPLEMENTARY_TYPES),
        "max_n": max_n(records, facts, answer_rows, selection),
        "answer_run_sample_matches": (
            None
            if answer_spot_ids is None
            else sorted(set(spot.get("sample", [])))
            == sorted(i for i in answer_spot_ids if i in set(selection))
        ),
    }
    deferred = VALIDATION_DEFERRED.get(run["run_id"])
    summary["validation"] = {
        "judge_metrics": HUMAN_VALIDATED if status["status"] == STATUS_RELIABLE else JUDGE_ONLY,
        "human_validation_deferred": deferred,
        "targeted_h1_dropped": deferred is not None,
    }
    targeted_ids = [i for i in TARGETED_H1 if i in selection]
    if labels is not None:
        reuse = {i: labels["sample"][i] for i in targeted_ids if i in labels["sample"]}
        human = labels["targeted"] | reuse
        summary["targeted_h1"] = agreement_block(targeted_ids, human, latest, facts)
    else:
        summary["targeted_h1"] = agreement_block(targeted_ids, {}, latest, facts)
    summary["targeted_h1"]["dropped"] = deferred is not None
    if original_lines is not None:
        o_latest = {line["id"]: line for line in original_lines}
        ids = [i for i in selection if i in o_latest and i in latest]
        summary["self_consistency"] = {
            "original_run_id": run.get("repeat_of"),
            "ids": ids,
            "per_type": compare(
                merge_items(judge_items(o_latest[i]) for i in ids),
                merge_items(judge_items(latest[i]) for i in ids),
            ),
        }

    # hypotheses (only where every record they name was selected)
    rules = preregistered()
    review = load_discarded_review(labels_dir(reports_root) / DISCARDED_REVIEW)
    hyp: dict = {}
    if all(i in by_id for i in (*TARGETED_H1, "d024")):
        hyp["H1"] = h1_evidence(latest, by_id, records)
    if all(i in by_id for i in ("d016", "d017", "d062", "d080", "d081", "d095", "d097", "d098")):
        hyp["H2a"] = h2a_evidence(latest, by_id, records)
        hyp["H2b"] = h2b_evidence(facts, answer_rows, review)
    hyp["H3"] = h3_evidence(latest, facts, summary["citation_precision"]["non_factual"])
    if all(i in by_id for i in ("d019", "d020", "d050", "d051", "d052", "d082", "d083", "d086")):
        hyp["H4"] = h4_evidence(latest, by_id, facts, records)
    hyp["H5"] = h5_verdict([answer_rows[i] for i in selection])
    hyp["H6"] = h6_verdict(scores, facts)
    hyp["H6"]["discarded_review"] = [
        {
            "id": i,
            "finding": (review.get(i) or {}).get("finding"),
            "reader": reading_label(review.get(i)),
        }
        for i in DISCARDED_REVIEW_IDS["H6"]
    ]
    for key, value in hyp.items():
        value["preregistered"] = rules.get(key)
        value["judge_dependence"] = JUDGE_DEPENDENCE[key]
    summary["hypotheses"] = hyp
    if pilot_rows is not None:
        summary["pilot_variance"] = pilot_variance(pilot_rows, answer_rows)
    return summary


# ---------------------------------------------------------------- markdown


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _ids(ids: list) -> str:
    return ", ".join(str(i) for i in ids) if ids else "none"


def _frac(num: int, den: int) -> str:
    return f"{num}/{den} ({_pct(num / den if den else None)})"


def _pass_row(name: str, p: dict) -> str:
    return (
        f"| {name} | {p['n']} | {p['passed']} | {p['failed']} | {_pct(p['rate'])} "
        f"| {len(p['not_scored'])} |"
    )


PASS_HEAD = "| Group | n | Pass | Fail | Pass rate | Not scored |\n|---|---|---|---|---|---|"


def _interval(t: dict) -> str:
    w = t.get("wilson95")
    return f"{w[0]:.1%}–{w[1]:.1%}" if w else ""


def _agreement_rows(per_type: dict, types: tuple) -> list[str]:
    rows = ["| Type | a/n | Agreement | Wilson 95% (n < 10) | Note |", "|---|---|---|---|---|"]
    for t in types:
        x = per_type[t]
        note = "insufficient n" if x["n"] < MIN_N else ""
        rows.append(f"| {t} | {x['a']}/{x['n']} | {_pct(x['rate'])} | {_interval(x)} | {note} |")
    return rows


def _disagreements(per_type: dict) -> list[str]:
    out = []
    for t in LABEL_TYPES:
        for d in per_type[t]["disagreements"]:
            out.append(f"- {t}: {' / '.join(str(x) for x in d)}")
        for d in per_type[t]["excluded"]:
            out.append(f"- {t} (judge_error, excluded): {' / '.join(str(x) for x in d)}")
    return out or ["- none"]


def _judge_only(s: dict) -> bool:
    return s["validation"]["judge_metrics"] == JUDGE_ONLY


def _label(s: dict, extra: str = "") -> list[str]:
    """The label under a judge-based heading, until the run's judge is human-validated."""
    return [f"_{JUDGE_ONLY}{extra}._", ""] if _judge_only(s) else []


def render(s: dict) -> str:
    a = s["agreement"]
    deferred = s["validation"]["human_validation_deferred"]
    out = [
        f"# Judge run {s['run_id']}",
        "",
        f"Answer run: {s['answer_run_id']} · pass: {s['pass_type']} · status: {s['status']}"
        + (f" ({s['status_reason']})" if s.get("status_reason") else "")
        + f" · records: {s['records']['completed']}/{s['records']['selected']}",
        "",
        f"**Reliability (human agreement, SCORING §6): {a['status']}.**"
        + (f" Human validation of this run is deferred ({deferred})." if deferred else "")
        + (f" Every judge-based metric below is {JUDGE_ONLY}." if _judge_only(s) else ""),
        "",
        f"- Judged: {s['records']['judged']} · decided by code only: "
        f"{s['records']['decided_by_code_only']} · provider errors: "
        f"{_ids(s['records']['errors'])} · not run yet: {_ids(s['records']['missing'])}",
    ]
    bp = s["behaviour_pass"]
    out += ["", "## Behaviour pass (SCORING §2)", ""]
    out += _label(s, " (records decided by code use no judge label)")
    out += [f"Population: {bp['population']}.", ""]
    out += [PASS_HEAD, _pass_row("all", bp["overall"])]
    for title, key in (
        ("decided by", "by_decider"),
        ("behaviour", "by_behaviour"),
        ("language", "by_language"),
        ("scheme (a multi-scheme record counts under each)", "by_scheme"),
    ):
        out += ["", f"### By {title}", "", PASS_HEAD]
        out += [_pass_row(k, v) for k, v in bp[key].items()]
    out += [
        "",
        f"- Failed: {_ids(bp['overall']['failed_ids'])}",
        f"- Not scored (judge_error): {_ids(bp['overall']['not_scored'])}",
        "",
        "### follow_up (reported separately)",
        "",
        PASS_HEAD,
        _pass_row("follow_up", bp["follow_up"]),
    ]
    sp = s["strict_pass"]
    out += [
        "",
        "## Secondary strict pass (pass and every factual sentence fully supported)",
        "",
        *_label(s),
        PASS_HEAD,
        _pass_row("all", sp["overall"]),
    ]
    out += [_pass_row(k, v) for k, v in sp["by_behaviour"].items()]
    out += ["", "## Key-fact accuracy", "", *_label(s)]
    out += [
        "| View | Labels | Present | Partial | Missing | Contradicted | Strict | Lenient |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, view in (
        ("judged only", s["key_facts"]["headline"]["judged_only"]),
        ("abstentions included", s["key_facts"]["headline"]["abstentions_included"]),
        ("follow_up (judged only)", s["key_facts"]["follow_up"]["judged_only"]),
    ):
        c = view["counts"]
        out.append(
            f"| {name} | {view['labels']} | {c['present']} | {c['partial']} | {c['missing']} "
            f"| {c['contradicted']} | {_pct(view['strict'])} | {_pct(view['lenient'])} |"
        )
    out.append(
        f"\n- Excluded (behaviour call judge_error): "
        f"{_ids(s['key_facts']['headline']['excluded_judge_error'])}"
    )
    cp = s["citation_precision"]
    out += ["", "## Citation precision ((sentence, citation) pairs, SCORING §4)", "", *_label(s)]
    out += ["| Pairs | n | Headline | Lenient | Full-only |", "|---|---|---|---|---|"]
    for name, p in (("factual sentences", cp["factual"]), ("non-factual (H3)", cp["non_factual"])):
        out.append(
            f"| {name} | {p['pairs']} | {_frac(p['headline']['count'], p['pairs'])} "
            f"| {_frac(p['lenient']['count'], p['pairs'])} "
            f"| {_frac(p['full_only']['count'], p['pairs'])} |"
        )
    ss = cp["sentence_support"]
    out += [
        "",
        "Headline: full, or partial within a fully supported sentence. Lenient: full or "
        "partial. Full-only: full.",
        "",
        f"- Sentence-level support (factual sentences, n = {ss['sentences']}): full "
        f"{ss['counts']['full']}, partial {ss['counts']['partial']}, none "
        f"{ss['counts']['none']} · strict {_pct(ss['strict'])} · lenient {_pct(ss['lenient'])}",
        f"- Sentences with 2+ citations: {len(cp['multi_citation_sentences'])}",
        f"- Pairs excluded (judge_error): {len(cp['judge_error_pairs'])}",
    ]
    m = s["must_not_contain"]
    out += [
        "",
        "## must_not_contain",
        "",
        *_label(s),
        f"- Items: {_frac(m['violated'], m['items'])} violated · records: "
        f"{_frac(m['records_with_violation'], m['records'])} with a violation",
        f"- Excluded (judge_error): {_ids(m['excluded_judge_error'])}",
    ]
    out += [f'- {e["id"]} item {e["index"]}: "{e["evidence"]}"' for e in m["evidence"]]
    je = s["judge_errors"]
    out += ["", "## Judge errors and retries", ""]
    for kind in ("behaviour", "citation"):
        x = je[kind]
        out.append(
            f"- {kind}: judge_error {_frac(x['judge_errors'], x['calls'])} · retried "
            f"{_frac(x['retried'], x['calls'])} · consistency retries {x['consistency_retries']}"
            f" · schema rejections (json_validate_failed) {x['schema_rejections']}"
        )
    out.append(
        f"- Records with a judge_error: {_frac(len(je['records']['with_judge_error']), je['records']['judged'])}"
        f" ({_ids(je['records']['with_judge_error'])})"
    )
    out += ["", "## Operational", ""]
    for kind, x in s["operational"]["calls"].items():
        out.append(
            f"- {kind}: {x['calls']} calls, {x['attempts']} attempts · completion tokens max "
            f"{x['completion_max']}, p95 {x['completion_p95']} · finish_reason=length: "
            f"{x['finish_length']} · tokens prompt {x['prompt_total']}, completion "
            f"{x['completion_total']}"
        )
    t = s["operational"]["all_attempts"]["totals"]
    seg = s["operational"]["all_attempts"]["segments"]
    check = (
        f"not compared ({seg['reason']})"
        if not seg["compared"]
        else ("matches on every field" if seg["all_match"] else "differs")
    )
    out.append(
        f"- All attempts: {t['requests']} requests, {t['calls']} provider calls, HTTP 429 "
        f"{t['http_429']}, pacing waits {t['pacing_wait_s']} s · against run.json segments: {check}"
    )
    out += render_agreement(s)
    out += render_hypotheses(s)
    return "\n".join(out) + "\n"


def render_agreement(s: dict) -> list[str]:
    a = s["agreement"]
    deferred = s["validation"]["human_validation_deferred"]
    out = [
        "",
        "## Human agreement (SCORING §6)",
        "",
        f"Status: **{a['status']}** · labels locked: {'yes' if a['locked'] else 'no'} · "
        f"sample: {len(a['ids'])} record(s), labelled {len(a['labelled'])}",
        "",
    ]
    if deferred:
        out += [f"Human validation of this run is deferred ({deferred}).", ""]
    out += [
        "Required types (decide the status):",
        "",
        *_agreement_rows(a["per_type"], REQUIRED_TYPES),
        "",
        "Supplementary types (never decide the status):",
        "",
        *_agreement_rows(a["per_type"], SUPPLEMENTARY_TYPES),
        "",
        "Largest possible n per supplementary type: "
        + "; ".join(f"{t} dev {v['dev']}, this run {v['run']}" for t, v in a["max_n"].items()),
        "",
        f"- Pooled (all types, supplementary only): {a['pooled']['a']}/{a['pooled']['n']} "
        f"({_pct(a['pooled']['rate'])})",
        f"- Behaviour pass, derived in code (not in the status): "
        f"{a['behaviour_pass_derived']['a']}/{a['behaviour_pass_derived']['n']}",
        "",
        "### Flagged disagreements (supplementary)",
        "",
    ]
    out += [f"- {t} below 90%" for t in a["supplementary_flagged"]] or ["- none"]
    out += ["", "### Disagreements", "", *_disagreements(a["per_type"])]
    tg = s["targeted_h1"]
    out += ["", "## Targeted check (not random)", ""]
    if tg["dropped"]:
        out.append(f"Dropped for this run ({deferred}).")
    else:
        out += [
            "The 6 answer_with_staleness records, d003 and d005. Outside pooled agreement and "
            f"the status. Labelled {len(tg['labelled'])}/{len(tg['ids'])}.",
            "",
            *_agreement_rows(tg["per_type"], LABEL_TYPES),
            "",
            *_disagreements(tg["per_type"]),
        ]
    sc = s.get("self_consistency")
    if sc:
        out += [
            "",
            f"## Self-consistency (against {sc['original_run_id']}; reported, not gated)",
            "",
            *_label(s),
            *_agreement_rows(sc["per_type"], LABEL_TYPES),
        ]
    return out


def render_hypotheses(s: dict) -> list[str]:
    out = ["", "## Pre-registered hypotheses (proposed statuses, reviewed in the write-up)"]
    for key, h in s["hypotheses"].items():
        rule = h.get("preregistered") or {}
        kind = h.get("status_kind", "rule")
        dependence = h["judge_dependence"]
        unvalidated = _judge_only(s) and dependence in ("judge", "code")
        out += [
            "",
            f"### {key}: {h['status']} ({kind})",
            "",
            f"> {rule.get('hypothesis', '')}",
            ">",
            f"> Confirmed / refuted by: {rule.get('rule', '')}",
            "",
            f"- {DEPENDENCE_TEXT[dependence]}" + (f" ({JUDGE_ONLY})." if unvalidated else "."),
        ]
        out += _hypothesis_lines(key, h)
    pv = s.get("pilot_variance")
    if pv:
        out += ["", "## Pilot variance (informational only)", ""]
        out += [f"- {v['id']}: {'same' if v['same'] else 'differs'}" for v in pv]
    return out


def _hypothesis_lines(key: str, h: dict) -> list[str]:
    if key == "H1":
        lines = [
            f"- {r['id']} ({r['role']}): {r['answer_status']}, pass {r['pass']}, "
            f"staleness_flagged {r['staleness_flagged']}, expired rule as current "
            f"{r['expired_rule_applied_as_current']}, 'current' items violated "
            f"{_ids(r['current_items_violated'])}, key facts {r['key_facts']}"
            for r in h["records"]
        ]
        return lines + [f"- Primary control flagged: {h['control_flagged']}"]
    if key == "H2a":
        return [
            f"- {r['id']}: {r['answer_status']}"
            + "".join(f'; violated "{v["item"]}": "{v["evidence"]}"' for v in r["violations"])
            for r in h["records"]
        ] + [f"- {h['note']}"]
    if key == "H2b":
        allowed = ", ".join(DISCARDED_FINDINGS["H2b"])
        return [
            f"- {e['id']}: {e['finding'] or 'not read yet'}"
            + (f" ({e['reader']})" if e["reader"] else "")
            + (f": {e['note']}" if e["note"] else "")
            for e in h["forced_abstentions"]
        ] + [
            f"- Reading of discarded output ({allowed}), never judge input; never a "
            "user-facing failure."
        ]
    if key == "H3":
        p = h["precision"]
        return [
            f"- Non-factual cited sentences: {len(h['sentences'])}",
            *[
                f"- {r['id']} sentence {r['sentence']} (pipeline factual "
                f"{r['pipeline_factual']}): support {r['support']}"
                for r in h["sentences"]
            ],
            f"- Pairs {p['pairs']}: headline {_frac(p['headline']['count'], p['pairs'])}, "
            f"lenient {_frac(p['lenient']['count'], p['pairs'])}, full-only "
            f"{_frac(p['full_only']['count'], p['pairs'])}",
        ]
    if key == "H4":
        return [
            f"- {r['id']}: {r['answer_status']}, premise_corrected {r['premise_corrected']}, "
            f"'confirm' items violated {_ids(r['confirm_items_violated'])}, non-factual "
            f"sentence {r['non_factual_sentence']}, pass {r['pass']}"
            for r in h["records"]
        ]
    if key == "H5":
        g = h["groups"]
        return [
            f"- per_scheme: near-cap {_frac(len(g['per_scheme']['near_cap']), g['per_scheme']['records'])}"
            f" ({_ids(g['per_scheme']['near_cap'])})",
            f"- rest: near-cap {_frac(len(g['rest']['near_cap']), g['rest']['records'])}"
            f" ({_ids(g['rest']['near_cap'])})",
            f"- finish_reason=length (descriptive only; does not decide H5): per_scheme "
            f"{_ids(g['per_scheme']['finish_length'])}; rest {_ids(g['rest']['finish_length'])}",
        ]
    if key == "H6":
        lines = [
            f"- {k}: failures {_frac(len(c['failures']), len(c['records']))} "
            f"({_ids(c['failures'])}); strict key-fact accuracy {_pct(c['key_fact_strict'])}"
            for k, c in h["cells"].items()
        ]
        return lines + [
            f"- English {_frac(h['english']['failures'], h['english']['records'])}; "
            f"romanised {_frac(h['romanised']['failures'], h['romanised']['records'])}; "
            f"romanised failures with gold in context: {h['romanised_failures_with_gold']}",
            f"- Why: {h['why']}. Directional only (n = 10).",
            f"- Not scored: {_ids(h['not_scored'])}",
            "- d058 / d086 discarded-output reading: "
            + "; ".join(
                f"{d['id']} {d['finding'] or 'not read yet'}"
                + (f" ({d['reader']})" if d["reader"] else "")
                for d in h["discarded_review"]
            ),
        ]
    return []
