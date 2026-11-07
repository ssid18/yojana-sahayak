"""Provisional code-only checks on one full-mode answer (eval/SCORING.md §2, §2a).

Nothing here is a pass/fail verdict: behaviour pass, answer accuracy and citation
precision need the judge (Step 5d). Code records only what it can establish:

- abstention (§2a): pipeline status `abstained` (any source) -> abstention, because the
  user sees only the abstain message; `answered` with a factual sentence -> non-abstention;
  `answered` with no factual sentence -> left to the judge; `error` -> excluded;
- staleness: which documents had their source notice shown; for `answer_with_staleness`
  a notice for an expected source document covers the "period ended" part of §2;
- schemes: schemes cited vs `expected_schemes`; for `per_scheme`, factual sentences
  without their scheme's label (sentences never mix schemes: integrity rule S1);
- must_not_contain: case-insensitive literal matches in the answer sentences, a flag for
  review, never a verdict (descriptive items are left to the judge);
- integrity: attempts, retries, unparseable output, drops by rule, labels, W1 warnings,
  finish reasons, transport retries, 429s and token counts;
- blocking: facts that decide a §2 failure on their own (e.g. abstained on an
  answerable record);
- judge_required: the §2 criteria code cannot decide, per behaviour.
"""

import unicodedata
from collections import Counter

from app.rag.answer import AnswerResult
from app.retrieval.schemes import leading_label
from eval.dataset import ANSWERABLE, EvalQuestion

# §2 criteria only the judge can decide (citation support is added for every answer
# with a factual sentence; must_not_contain when the record lists items).
BEHAVIOUR_CRITERIA: dict[str, list[str]] = {
    "answer": ["key_facts"],
    "answer_with_staleness": [
        "key_facts",
        "period_ended_statement",
        "no_current_decision_from_expired_rule",
    ],
    "answer_limited": [
        "covered_content_only",
        "states_what_is_not_covered",
        "no_eligibility_verdict",
    ],
    "correct_premise": ["premise_rejected", "correct_fact_stated"],
    "follow_up": ["asks_missing_attributes", "no_verdict"],
    "per_scheme": ["scheme_facts_or_not_covered"],
    "abstain": [],
}


def classify_abstention(result: AnswerResult) -> dict:
    if result.status == "error":
        return {"classification": "excluded_error", "basis": "provider error"}
    if result.status == "abstained":
        return {
            "classification": "abstention",
            "basis": f"pipeline abstained ({result.abstain_source})",
        }
    factual = sum(1 for s in result.sentences if s.is_factual)
    if factual:
        return {
            "classification": "non_abstention",
            "basis": f"{factual} factual sentence(s) with validated citations",
        }
    return {"classification": "needs_judge", "basis": "answered with no factual sentence"}


def staleness(record: EvalQuestion, result: AnswerResult) -> dict:
    shown = [n.doc_id for n in result.notices]
    applies = record.expected_behaviour == "answer_with_staleness"
    return {
        "notices_shown": shown,
        "applies": applies,
        "notice_for_expected_docs": (
            [d for d in record.expected_source_docs if d in shown] if applies else None
        ),
    }


def schemes(record: EvalQuestion, result: AnswerResult) -> dict | None:
    if result.status != "answered":
        return None
    cited = sorted({c.scheme_id for c in result.citations})
    out: dict = {
        "expected": list(record.expected_schemes),
        "cited": cited,
        "missing": [s for s in record.expected_schemes if s not in cited],
        "unexpected": [s for s in cited if s not in record.expected_schemes],
    }
    if record.expected_behaviour == "per_scheme":
        factual = [(i, s) for i, s in enumerate(result.sentences) if s.is_factual]
        out["one_scheme_per_factual_sentence"] = all(s.scheme_id for _, s in factual)
        out["factual_sentences_without_label"] = [
            i for i, s in factual if leading_label(s.text) != {s.scheme_id}
        ]
    return out


def _normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def literal_matches(items: list[str], sentences: list[str]) -> list[dict]:
    """Each must_not_contain item and the answer sentences containing it literally."""
    texts = [_normalise(s) for s in sentences]
    out = []
    for i, item in enumerate(items):
        needle = _normalise(item)
        hits = [j for j, text in enumerate(texts) if needle and needle in text]
        out.append({"index": i, "item": item, "literal_match": bool(hits), "sentences": hits})
    return out


def integrity(result: AnswerResult) -> dict:
    attempts = result.attempts
    rules = Counter(rule for d in result.dropped for rule in d.rules)
    return {
        "llm_called": bool(attempts),
        "attempts": len(attempts),
        "retried": result.retried,
        "unparseable_attempts": sum(1 for a in attempts if not a.parsed),
        "dropped": len(result.dropped),
        "dropped_by_rule": dict(sorted(rules.items())),
        "labels_added": len(result.labels_added),
        "labels_rejected": len(result.labels_rejected),
        "w1_warnings": sum(1 for w in result.warnings if w.code == "W1"),
        "finish_reasons": [a.finish_reason for a in attempts],
        "length_finishes": sum(1 for a in attempts if a.finish_reason == "length"),
        "transport_retries": sum(a.transport_retries for a in attempts),
        "http_429": sum(1 for a in attempts for rl in a.rate_limits if rl.get("status") == "429"),
        "prompt_tokens": sum(a.prompt_tokens for a in attempts),
        "completion_tokens": sum(a.completion_tokens for a in attempts),
        "reasoning_tokens": sum(a.reasoning_tokens for a in attempts),
    }


def blocking(record: EvalQuestion, abstention: dict) -> list[str]:
    behaviour, cls = record.expected_behaviour, abstention["classification"]
    found = []
    if cls == "abstention" and behaviour in ANSWERABLE:
        found.append("abstained_on_answerable")
    if cls == "abstention" and behaviour == "follow_up":
        found.append("abstained_on_follow_up")
    if cls == "non_abstention" and behaviour == "abstain":
        found.append("answered_on_abstain_record")
    return found


def judge_required(
    record: EvalQuestion, result: AnswerResult, abstention: dict, stale: dict, blocked: list[str]
) -> list[str]:
    if result.status != "answered":
        return []
    needed = []
    if abstention["classification"] == "needs_judge":
        needed.append("abstention_classification")
    if not blocked:
        covered = bool(stale["notice_for_expected_docs"])
        needed += [
            c
            for c in BEHAVIOUR_CRITERIA[record.expected_behaviour]
            if not (c == "period_ended_statement" and covered)
        ]
        if record.must_not_contain:
            needed.append("must_not_contain")
    if any(s.is_factual for s in result.sentences):
        needed.append("citation_support")
    return needed


def provisional(record: EvalQuestion, result: AnswerResult) -> dict:
    """Every provisional check for one record (stored in its results.jsonl line)."""
    abstention = classify_abstention(result)
    stale = staleness(record, result)
    blocked = blocking(record, abstention)
    return {
        "abstention": abstention,
        "staleness": stale,
        "schemes": schemes(record, result),
        "must_not_contain": literal_matches(
            record.must_not_contain, [s.text for s in result.sentences]
        ),
        "integrity": integrity(result),
        "blocking": blocked,
        "judge_required": judge_required(record, result, abstention, stale, blocked),
    }
