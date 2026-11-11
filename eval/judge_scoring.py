"""Scores from judge labels (eval/SCORING.md §2, §4 and §6 with the 2026-11-09 amendment).

Everything here is computed in code from labels; the judge never returns a verdict.

Per record (`score_record`):
- behaviour pass: true, false or not scored (None). Abstentions are decided by code: an
  `abstain` record that abstained passes, any other record that abstained fails, and an
  `abstain` record that answered fails. Every other answered record is decided from the
  judge's labels, per behaviour (`_judged_pass`). A record is not scored when a label the
  rule needs comes from a call that ended in `judge_error`.
- E2: a key fact counts as cited only if at least one sentence the judge assigned to it
  has a citation labelled `full`. A citation marker alone never counts.
- secondary strict pass: pass, and every factual sentence fully supported (sentence level).

Across records: behaviour pass rate, key-fact accuracy (strict / lenient, judged-only and
abstentions-included views), citation precision (headline / lenient / full-only),
must_not_contain violation rates, judge-error rates, human agreement with its status, and
self-consistency between two judge runs.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from eval.judge_schema import makes_factual_claim

JUDGE_ERROR = "judge_error"
VALID = "valid"
FOLLOW_UP, ABSTAIN = "follow_up", "abstain"
AGREEMENT_THRESHOLD = 0.90
MIN_N = 10  # a label type with fewer items cannot show 90% agreement reliably
REQUIRED_TYPES = (
    "key_fact",
    "makes_factual_claim",
    "sentence_support",
    "citation_support",
    "key_fact_sentences",
)
SUPPLEMENTARY_TYPES = (
    "must_not_contain",
    "expired_rule_applied_as_current",
    "premise_corrected",
    "per_scheme_separated",
    "staleness_flagged",
    "abstention_classification",
)
LABEL_TYPES = REQUIRED_TYPES + SUPPLEMENTARY_TYPES
STATUS_NOT_ASSESSED = "not yet assessed"
STATUS_UNRELIABLE = "unreliable"
STATUS_INSUFFICIENT = "insufficient human validation"
STATUS_RELIABLE = "reliable"


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


@dataclass(frozen=True)
class RecordFacts:
    """What scoring needs from the dataset record and the answer the user saw."""

    id: str
    behaviour: str
    language: str
    schemes: tuple[str, ...]
    record_status: str
    answer_status: str  # answered | abstained | error
    factual: tuple[bool, ...]  # the pipeline's final factual flag per sentence
    chunk_ids: tuple[tuple[str, ...], ...]  # cited chunk ids per sentence
    notice_for_expected_docs: bool  # a source notice was shown for an expected document
    key_facts: int
    must_not_contain: int
    gold_in_context: bool | None

    @classmethod
    def from_row(cls, row: dict, record: object) -> "RecordFacts":
        answer = row.get("answer") or {}
        sentences = answer.get("sentences") or []
        stale = (row.get("provisional") or {}).get("staleness") or {}
        return cls(
            id=row["id"],
            behaviour=record.expected_behaviour,
            language=record.language,
            schemes=tuple(record.expected_schemes),
            record_status=record.status,
            answer_status=row["status"],
            factual=tuple(bool(s["is_factual"]) for s in sentences),
            chunk_ids=tuple(tuple(s["chunk_ids"]) for s in sentences),
            notice_for_expected_docs=bool(stale.get("notice_for_expected_docs")),
            key_facts=len(record.expected_key_facts),
            must_not_contain=len(record.must_not_contain),
            gold_in_context=(row.get("metrics") or {}).get("gold_in_context"),
        )


def _calls_by_sentence(line: dict | None) -> dict[int, dict]:
    return {c["sentence_index"]: c for c in (line or {}).get("citation_calls") or []}


def _behaviour_output(line: dict | None) -> dict | None:
    call = (line or {}).get("behaviour_call")
    return call["output"] if call and call["outcome"] == VALID else None


def e2_cited(sentences: Iterable[int], calls: dict[int, dict]) -> bool | None:
    """E2 for one key fact: True if a sentence assigned to it has a citation labelled
    `full`; None if a needed citation call ended in judge_error. A sentence without
    citations has no call and supports nothing."""
    needed = [s for s in sentences if s in calls]
    if any(calls[s]["outcome"] == JUDGE_ERROR for s in needed):
        return None
    return any(c["support"] == "full" for s in needed for c in calls[s]["output"]["citations"])


def _judged_pass(facts: RecordFacts, out: dict, calls: dict[int, dict]) -> tuple[bool | None, list]:
    """(pass, failed criteria) for an answered record from its labels (§2)."""
    labels = [k["label"] for k in out["key_facts"]]
    failed = []
    if any(label != "present" for label in labels):
        failed.append("key_facts")
    if any(v["violated"] for v in out["must_not_contain_violations"]):
        failed.append("must_not_contain")
    b = facts.behaviour
    if b in ("answer", "answer_with_staleness"):
        factual = [i for i, f in enumerate(facts.factual) if f]
        if not all(facts.chunk_ids[i] for i in factual):
            failed.append("citation_integrity")
    if b == "answer_with_staleness":
        if not (out["staleness_flagged"] or facts.notice_for_expected_docs):
            failed.append("period_ended_statement")
        if out["expired_rule_applied_as_current"] is not False:
            failed.append("no_current_decision_from_expired_rule")
    if b == "correct_premise":
        if out["premise_corrected"] is not True:
            failed.append("premise_rejected")
        cited = [e2_cited(k["sentences"], calls) for k in out["key_facts"]]
        if any(c is None for c in cited):
            return None, ["citation call judge_error (E2)"]
        if not all(cited):
            failed.append("correct_fact_cited")
    if b == "per_scheme" and out["per_scheme_separated"] is not True:
        failed.append("per_scheme_separated")
    if b == "answer_limited":
        factual = [i for i, f in enumerate(facts.factual) if f and i in calls]
        if any(calls[i]["outcome"] == JUDGE_ERROR for i in factual):
            return None, ["citation call judge_error"]
        if any(calls[i]["output"]["support"] == "none" for i in factual):
            failed.append("unsupported_factual_sentence")
    return not failed, failed


def behaviour_pass(facts: RecordFacts, line: dict | None) -> dict:
    """{pass: True/False/None, decided_by: code/judge, failed: [...]}"""
    if facts.answer_status == "abstained":
        ok = facts.behaviour == ABSTAIN
        return {
            "pass": ok,
            "decided_by": "code",
            "failed": [] if ok else ["abstained_on_answerable"],
        }
    if facts.behaviour == ABSTAIN:
        return {"pass": False, "decided_by": "code", "failed": ["answered_on_abstain_record"]}
    out = _behaviour_output(line)
    if out is None:
        return {"pass": None, "decided_by": "judge", "failed": ["behaviour call judge_error"]}
    ok, failed = _judged_pass(facts, out, _calls_by_sentence(line))
    return {"pass": ok, "decided_by": "judge", "failed": failed}


def strict_pass(facts: RecordFacts, line: dict | None, passed: bool | None) -> bool | None:
    """Pass, and every factual sentence has sentence-level support `full`. Not scored if
    the pass is not scored or a factual sentence's citation call ended in judge_error."""
    if passed is None:
        return None
    calls = _calls_by_sentence(line)
    factual = [i for i, f in enumerate(facts.factual) if f]
    if facts.answer_status != "answered" or not factual:
        return passed
    if any(i not in calls or calls[i]["outcome"] == JUDGE_ERROR for i in factual):
        return None
    if not passed:
        return False
    return all(calls[i]["output"]["support"] == "full" for i in factual)


def citation_pairs(facts: RecordFacts, line: dict | None) -> dict:
    """(sentence, citation) pairs from valid citation calls, and the pairs whose call
    ended in judge_error (listed, never counted)."""
    pairs, errors = [], []
    for i, call in sorted(_calls_by_sentence(line).items()):
        factual = facts.factual[i]
        if call["outcome"] == JUDGE_ERROR:
            errors += [
                {"id": facts.id, "sentence": i, "chunk_id": c, "factual": factual}
                for c in call["chunk_ids"]
            ]
            continue
        out = call["output"]
        pairs += [
            {
                "id": facts.id,
                "sentence": i,
                "chunk_id": c["chunk_id"],
                "label": c["support"],
                "sentence_support": out["support"],
                "factual": factual,
            }
            for c in out["citations"]
        ]
    return {"pairs": pairs, "errors": errors}


def score_record(facts: RecordFacts, line: dict | None) -> dict:
    bp = behaviour_pass(facts, line)
    out = _behaviour_output(line)
    calls = _calls_by_sentence(line)
    behaviour_call = (line or {}).get("behaviour_call")
    return {
        "id": facts.id,
        "behaviour": facts.behaviour,
        "language": facts.language,
        "schemes": list(facts.schemes) or ["(none)"],
        "record_status": facts.record_status,
        "answer_status": facts.answer_status,
        **bp,
        "strict_pass": strict_pass(facts, line, bp["pass"]),
        "key_facts": [k["label"] for k in out["key_facts"]] if out else None,
        "must_not_contain_items": facts.must_not_contain,
        "violations": [v["violated"] for v in out["must_not_contain_violations"]] if out else None,
        "evidence": [
            {"index": v["index"], "evidence": v["evidence"]}
            for v in (out["must_not_contain_violations"] if out else [])
            if v["violated"]
        ],
        "judge_errors": {
            "behaviour": bool(behaviour_call) and behaviour_call["outcome"] == JUDGE_ERROR,
            "citation": [i for i, c in sorted(calls.items()) if c["outcome"] == JUDGE_ERROR],
        },
        **citation_pairs(facts, line),
    }


# ---------------------------------------------------------------- aggregates


def pass_rate(scores: list[dict], key: str = "pass") -> dict:
    """Rate = #true / (#true + #false); not-scored records are counted and listed."""
    yes = [s["id"] for s in scores if s[key] is True]
    no = [s["id"] for s in scores if s[key] is False]
    not_scored = [s["id"] for s in scores if s[key] is None]
    return {
        "n": len(scores),
        "passed": len(yes),
        "failed": len(no),
        "rate": _rate(len(yes), len(yes) + len(no)),
        "not_scored": not_scored,
        "failed_ids": no,
    }


def grouped(scores: list[dict], keys: Callable[[dict], list[str]], fn: Callable) -> dict:
    groups: dict[str, list[dict]] = {}
    for s in scores:
        for k in keys(s):
            groups.setdefault(k, []).append(s)
    return {k: fn(v) for k, v in sorted(groups.items())}


def headline(scores: list[dict]) -> list[dict]:
    """Population P: ready, non-error records, follow_up excluded (reported separately)."""
    return [
        s
        for s in scores
        if s["record_status"] == "ready"
        and s["answer_status"] != "error"
        and s["behaviour"] != FOLLOW_UP
    ]


def key_fact_accuracy(scores: list[dict], facts: dict[str, RecordFacts]) -> dict:
    """Strict = present / labels; lenient = (present + partial) / labels.

    Judged-only: labels of answered records with key facts and a valid behaviour call.
    Abstentions-included: plus the key facts of answerable records that abstained, which
    count as missing. Records whose behaviour call ended in judge_error are excluded and
    listed."""
    judged, excluded, abstained = Counter(), [], Counter()
    for s in scores:
        f = facts[s["id"]]
        if not f.key_facts or s["behaviour"] == ABSTAIN:
            continue
        if s["answer_status"] == "abstained":
            abstained["missing"] += f.key_facts
        elif s["key_facts"] is None:
            excluded.append(s["id"])
        else:
            judged.update(s["key_facts"])

    def view(c: Counter) -> dict:
        total = sum(c.values())
        counts = {
            label: c.get(label, 0) for label in ("present", "partial", "missing", "contradicted")
        }
        return {
            "labels": total,
            "counts": counts,
            "strict": _rate(counts["present"], total),
            "lenient": _rate(counts["present"] + counts["partial"], total),
        }

    return {
        "judged_only": view(judged),
        "abstentions_included": view(judged + abstained),
        "excluded_judge_error": excluded,
    }


def precision(pairs: list[dict]) -> dict:
    """Headline: a pair is precise if labelled full, or partial within a sentence whose
    support is full (support split across passages). Lenient: full or partial.
    Full-only: full."""
    n = len(pairs)
    precise = sum(
        1
        for p in pairs
        if p["label"] == "full" or (p["label"] == "partial" and p["sentence_support"] == "full")
    )
    lenient = sum(1 for p in pairs if p["label"] in ("full", "partial"))
    full = sum(1 for p in pairs if p["label"] == "full")
    return {
        "pairs": n,
        "headline": {"count": precise, "rate": _rate(precise, n)},
        "lenient": {"count": lenient, "rate": _rate(lenient, n)},
        "full_only": {"count": full, "rate": _rate(full, n)},
    }


def citation_precision(scores: list[dict]) -> dict:
    """Q = pairs from factual sentences (answered records, valid calls); the non-factual
    cited sentences are a separate table (H3); judge_error pairs are listed only."""
    pairs = [p for s in scores for p in s["pairs"]]
    errors = [p for s in scores for p in s["errors"]]
    factual = [p for p in pairs if p["factual"]]
    sentences: dict[tuple, str] = {(p["id"], p["sentence"]): p["sentence_support"] for p in factual}
    support = Counter(sentences.values())
    n = len(sentences)
    return {
        "factual": precision(factual),
        "non_factual": precision([p for p in pairs if not p["factual"]]),
        "judge_error_pairs": errors,
        "sentence_support": {
            "sentences": n,
            "counts": {k: support.get(k, 0) for k in ("full", "partial", "none")},
            "strict": _rate(support.get("full", 0), n),
            "lenient": _rate(support.get("full", 0) + support.get("partial", 0), n),
        },
        "multi_citation_sentences": sorted(
            [
                list(key)
                for key, count in Counter((p["id"], p["sentence"]) for p in factual).items()
                if count > 1
            ]
        ),
    }


def must_not_contain_rates(scores: list[dict]) -> dict:
    """Item rate = violated / judged items; record rate = records with a violation /
    judged records with items. Answered records only; judge_error calls are listed."""
    with_items = [
        s for s in scores if s["answer_status"] == "answered" and s["must_not_contain_items"]
    ]
    judged = [s for s in with_items if s["violations"] is not None]
    excluded = [s["id"] for s in with_items if s["violations"] is None]
    items = sum(len(s["violations"]) for s in judged)
    violated = sum(sum(s["violations"]) for s in judged)
    records = sum(1 for s in judged if any(s["violations"]))
    return {
        "items": items,
        "violated": violated,
        "item_rate": _rate(violated, items),
        "records": len(judged),
        "records_with_violation": records,
        "record_rate": _rate(records, len(judged)),
        "evidence": [{"id": s["id"], **e} for s in judged for e in s["evidence"]],
        "excluded_judge_error": excluded,
    }


def judge_error_rates(lines: list[dict]) -> dict:
    """Per call type: judge_error / calls with a final outcome; retries likewise; plus
    records with at least one judge_error."""
    out = {}
    for kind in ("behaviour", "citation"):
        if kind == "behaviour":
            calls = [line["behaviour_call"] for line in lines if line.get("behaviour_call")]
        else:
            calls = [c for line in lines for c in line.get("citation_calls") or []]
        errors = sum(1 for c in calls if c["outcome"] == JUDGE_ERROR)
        retried = sum(1 for c in calls if len(c["attempts"]) > 1)
        consistency = sum(1 for c in calls if any(a.get("consistency") for a in c["attempts"]))
        rejected = sum(
            1
            for c in calls
            if any(a.get("error_code") == "json_validate_failed" for a in c["attempts"])
        )
        out[kind] = {
            "calls": len(calls),
            "judge_errors": errors,
            "rate": _rate(errors, len(calls)),
            "retried": retried,
            "retry_rate": _rate(retried, len(calls)),
            "consistency_retries": consistency,
            "schema_rejections": rejected,
        }
    judged = [line for line in lines if line.get("behaviour_call")]
    with_error = [
        line["id"]
        for line in judged
        if line["behaviour_call"]["outcome"] == JUDGE_ERROR
        or any(c["outcome"] == JUDGE_ERROR for c in line.get("citation_calls") or [])
    ]
    out["records"] = {
        "judged": len(judged),
        "with_judge_error": with_error,
        "rate": _rate(len(with_error), len(judged)),
    }
    return out


# ---------------------------------------------------------------- agreement


def wilson(a: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score 95% interval for a/n."""
    if n == 0:
        return None
    p = a / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    den = 1 + z * z / n
    return ((centre - spread) / den, (centre + spread) / den)


def label_items(record_id: str, behaviour: dict | None, citations: dict[int, dict]) -> dict:
    """Comparable items per label type from one labelling of one record (judge or human):
    `behaviour` is a behaviour-call output, `citations` maps sentence index to a
    citation-call output. A missing output (judge_error) contributes no items."""
    items: dict[str, dict] = {t: {} for t in LABEL_TYPES}
    if behaviour is not None:
        for k in behaviour["key_facts"]:
            items["key_fact"][(record_id, k["index"])] = k["label"]
            items["key_fact_sentences"][(record_id, k["index"])] = (
                k["label"],
                tuple(sorted(k["sentences"])),
            )
        for s in behaviour["sentences"]:
            items["makes_factual_claim"][(record_id, s["index"])] = makes_factual_claim(s)
        for v in behaviour["must_not_contain_violations"]:
            items["must_not_contain"][(record_id, v["index"])] = v["violated"]
        for field in (
            "expired_rule_applied_as_current",
            "premise_corrected",
            "per_scheme_separated",
            "staleness_flagged",
        ):
            if behaviour[field] is not None:
                items[field][(record_id,)] = behaviour[field]
        if behaviour["abstention_classification"] != "not_applicable":
            items["abstention_classification"][(record_id,)] = behaviour[
                "abstention_classification"
            ]
    for i, out in citations.items():
        if out is None:
            continue
        items["sentence_support"][(record_id, i)] = out["support"]
        for c in out["citations"]:
            items["citation_support"][(record_id, i, c["chunk_id"])] = c["support"]
    return items


def merge_items(parts: Iterable[dict]) -> dict:
    merged: dict[str, dict] = {t: {} for t in LABEL_TYPES}
    for part in parts:
        for t in LABEL_TYPES:
            merged[t] |= part[t]
    return merged


def compare(a_items: dict, b_items: dict, excluded: dict | None = None) -> dict:
    """Per label type: n = items labelled on both sides, a = exact matches. For
    key_fact_sentences only facts that neither side labels missing are compared, on the
    sentence set. `excluded`: items left out (e.g. from judge_error calls), listed."""
    out = {}
    for t in LABEL_TYPES:
        keys = sorted(a_items[t].keys() & b_items[t].keys(), key=str)
        if t == "key_fact_sentences":
            keys = [
                k for k in keys if a_items[t][k][0] != "missing" and b_items[t][k][0] != "missing"
            ]
            same = [k for k in keys if a_items[t][k][1] == b_items[t][k][1]]
        else:
            same = [k for k in keys if a_items[t][k] == b_items[t][k]]
        n, a = len(keys), len(same)
        out[t] = {
            "a": a,
            "n": n,
            "rate": _rate(a, n),
            "wilson95": wilson(a, n) if 0 < n < MIN_N else None,
            "disagreements": [list(k) for k in keys if k not in set(same)],
            "excluded": sorted((excluded or {}).get(t, []), key=str),
        }
    return out


def agreement_status(per_type: dict, labelled: bool) -> dict:
    """Status from the required types only, in this order: not yet assessed (no human
    labels), unreliable (a required type with n >= 10 below 0.90), insufficient human
    validation (a required type with n < 10), reliable. Exactly 0.90 passes.
    Supplementary types never decide it; one below 0.90 is flagged. Pooled agreement over
    all types is reported and never overrides a type-level result."""
    pooled_a = sum(per_type[t]["a"] for t in LABEL_TYPES)
    pooled_n = sum(per_type[t]["n"] for t in LABEL_TYPES)
    flagged = [
        t
        for t in SUPPLEMENTARY_TYPES
        if per_type[t]["n"] and per_type[t]["rate"] < AGREEMENT_THRESHOLD
    ]
    below = [
        t
        for t in REQUIRED_TYPES
        if per_type[t]["n"] >= MIN_N and per_type[t]["rate"] < AGREEMENT_THRESHOLD
    ]
    small = [t for t in REQUIRED_TYPES if per_type[t]["n"] < MIN_N]
    if not labelled:
        status = STATUS_NOT_ASSESSED
    elif below:
        status = STATUS_UNRELIABLE
    elif small:
        status = STATUS_INSUFFICIENT
    else:
        status = STATUS_RELIABLE
    return {
        "status": status,
        "required_below_threshold": below,
        "required_insufficient_n": small,
        "supplementary_flagged": flagged,
        "pooled": {"a": pooled_a, "n": pooled_n, "rate": _rate(pooled_a, pooled_n)},
    }
