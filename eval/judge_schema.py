"""Judge output (eval/SCORING.md §5b with its 2026-11-09 amendment): models, strict JSON
schemas, and the code checks every judge output passes before it is used.

Two call types:
- behaviour call, one per answered record: key-fact labels with the sentences that state
  each fact (E2), must_not_contain verdicts with quoted evidence, a `sentence_type` per
  sentence (scheme_fact / not_covered / referral_or_question; code derives
  `makes_factual_claim` = scheme_fact, the judge never returns it), the behaviour fields (null where they do not apply, including
  `expired_rule_applied_as_current`, E1), the abstention classification and a short reason;
- citation call, one per answer sentence that carries a citation: support for the sentence
  as a whole and for each cited passage on its own (E3).

There is no confidence field and the judge never returns a pass/fail verdict: behaviour
pass is computed in code (eval.judge_scoring).

A check failure is a list of `Problem`s. The runner retries a call once with those
problems listed, then records `judge_error` for it. `consistency` problems (sentence-level
support that contradicts the per-citation labels) are kept apart so the pilot can count
them.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

KEY_FACT_LABELS = ("present", "partial", "missing", "contradicted")
SUPPORT_LABELS = ("full", "partial", "none")
SENTENCE_TYPES = ("scheme_fact", "not_covered", "referral_or_question")
FACTUAL_SENTENCE_TYPE = "scheme_fact"
ABSTENTION_LABELS = ("abstention", "non_abstention", "not_applicable")
# Behaviour fields that are null unless they apply to the record (decided in code).
OPTIONAL_FIELDS = (
    "premise_corrected",
    "staleness_flagged",
    "expired_rule_applied_as_current",
    "per_scheme_separated",
)
REASON_MAX_CHARS = 300
BEHAVIOUR_SCHEMA_NAME, CITATION_SCHEMA_NAME = "judge_behaviour", "judge_citation"

KeyFactLabel = Literal["present", "partial", "missing", "contradicted"]
Support = Literal["full", "partial", "none"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class KeyFact(_Strict):
    index: int
    label: KeyFactLabel
    sentences: list[int]  # E2: the answer sentences that state this fact


class Violation(_Strict):
    index: int
    violated: bool
    evidence: str  # quoted span of the answer when violated, else ""


class SentenceLabel(_Strict):
    index: int
    sentence_type: Literal["scheme_fact", "not_covered", "referral_or_question"]


class BehaviourJudgment(_Strict):
    question_id: str
    key_facts: list[KeyFact]
    must_not_contain_violations: list[Violation]
    sentences: list[SentenceLabel]
    premise_corrected: bool | None
    staleness_flagged: bool | None
    expired_rule_applied_as_current: bool | None  # E1
    per_scheme_separated: bool | None
    abstention_classification: Literal["abstention", "non_abstention", "not_applicable"]
    reason: str


class CitationLabel(_Strict):
    chunk_id: str
    support: Support  # E3: this passage on its own


class CitationJudgment(_Strict):
    question_id: str
    sentence_index: int
    support: Support  # all of the sentence's cited passages together
    citations: list[CitationLabel]


def _object(properties: dict) -> dict:
    """Strict-mode object: every property required, nothing else allowed."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


_BOOL_OR_NULL = {"type": ["boolean", "null"]}
_SUPPORT = {"type": "string", "enum": list(SUPPORT_LABELS)}

BEHAVIOUR_SCHEMA: dict = _object(
    {
        "question_id": {"type": "string"},
        "key_facts": {
            "type": "array",
            "items": _object(
                {
                    "index": {"type": "integer"},
                    "label": {"type": "string", "enum": list(KEY_FACT_LABELS)},
                    "sentences": {"type": "array", "items": {"type": "integer"}},
                }
            ),
        },
        "must_not_contain_violations": {
            "type": "array",
            "items": _object(
                {
                    "index": {"type": "integer"},
                    "violated": {"type": "boolean"},
                    "evidence": {"type": "string"},
                }
            ),
        },
        "sentences": {
            "type": "array",
            "items": _object(
                {
                    "index": {"type": "integer"},
                    "sentence_type": {"type": "string", "enum": list(SENTENCE_TYPES)},
                }
            ),
        },
        **dict.fromkeys(OPTIONAL_FIELDS, _BOOL_OR_NULL),
        "abstention_classification": {"type": "string", "enum": list(ABSTENTION_LABELS)},
        "reason": {"type": "string"},
    }
)
CITATION_SCHEMA: dict = _object(
    {
        "question_id": {"type": "string"},
        "sentence_index": {"type": "integer"},
        "support": _SUPPORT,
        "citations": {
            "type": "array",
            "items": _object({"chunk_id": {"type": "string"}, "support": _SUPPORT}),
        },
    }
)


def schema_sha256(schema: dict) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- what applies


def makes_factual_claim(sentence: dict) -> bool:
    """Derived in code from one sentence label (judge or human): the judge returns only
    the sentence type."""
    return sentence["sentence_type"] == FACTUAL_SENTENCE_TYPE


def applicable_fields(behaviour: str, notices_shown: bool, factual_sentences: int) -> tuple:
    """Behaviour fields that must be answered (true/false) for this record; the rest are
    null. `abstention_classification` is asked only when the pipeline answered with no
    factual sentence (SCORING §2a); otherwise it must be `not_applicable`."""
    fields = []
    if behaviour == "correct_premise":
        fields.append("premise_corrected")
    if behaviour == "answer_with_staleness":
        fields.append("staleness_flagged")
    if notices_shown or behaviour == "answer_with_staleness":
        fields.append("expired_rule_applied_as_current")
    if behaviour == "per_scheme":
        fields.append("per_scheme_separated")
    if factual_sentences == 0:
        fields.append("abstention_classification")
    return tuple(fields)


# ---------------------------------------------------------------- checks


@dataclass(frozen=True)
class Problem:
    kind: str  # format | completeness | applicability | evidence | length | consistency
    message: str


_MARKER = re.compile(r"\[[0-9]+\]")


def normalise(text: str) -> str:
    """NFC, case-folded, citation markers removed, whitespace collapsed."""
    text = _MARKER.sub(" ", unicodedata.normalize("NFC", text))
    return " ".join(text.casefold().split())


def _indices(problems: list[Problem], what: str, got: list[int], n: int) -> None:
    if sorted(got) != list(range(n)):
        problems.append(
            Problem("completeness", f"{what}: expected exactly one entry for each index 0-{n - 1}")
            if n
            else Problem("completeness", f"{what}: expected no entries")
        )


def parse(content: str, model: type[BaseModel]) -> tuple[BaseModel | None, list[Problem]]:
    try:
        return model.model_validate_json(content), []
    except (ValidationError, ValueError):
        return None, [Problem("format", "the output was not valid JSON in the required format")]


def check_behaviour(
    out: BehaviourJudgment,
    *,
    question_id: str,
    key_facts: int,
    must_not_contain: int,
    sentence_texts: list[str],
    applicable: tuple,
) -> list[Problem]:
    """Completeness, indices, E2, evidence, which fields apply and the reason length."""
    problems: list[Problem] = []
    n = len(sentence_texts)
    if out.question_id != question_id:
        problems.append(Problem("completeness", f"question_id must be {question_id!r}"))
    _indices(problems, "key_facts", [k.index for k in out.key_facts], key_facts)
    for k in out.key_facts:
        if len(set(k.sentences)) != len(k.sentences) or any(not 0 <= s < n for s in k.sentences):
            problems.append(
                Problem(
                    "completeness",
                    f"key fact {k.index}: sentences must be distinct indices 0-{n - 1}",
                )
            )
        if (k.label == "missing") != (not k.sentences):
            problems.append(
                Problem(
                    "completeness",
                    f"key fact {k.index}: list the sentences that state it, and only "
                    "when it is not missing",
                )
            )
    _indices(
        problems,
        "must_not_contain_violations",
        [v.index for v in out.must_not_contain_violations],
        must_not_contain,
    )
    answer = normalise(" ".join(sentence_texts))
    for v in out.must_not_contain_violations:
        if v.violated and not (normalise(v.evidence) and normalise(v.evidence) in answer):
            problems.append(
                Problem(
                    "evidence",
                    f"must_not_contain {v.index}: evidence must quote the answer exactly",
                )
            )
        if not v.violated and v.evidence:
            problems.append(
                Problem("evidence", f"must_not_contain {v.index}: evidence must be empty")
            )
    _indices(problems, "sentences", [s.index for s in out.sentences], n)
    for field in OPTIONAL_FIELDS:
        value = getattr(out, field)
        if field in applicable and value is None:
            problems.append(Problem("applicability", f"{field} applies: answer true or false"))
        if field not in applicable and value is not None:
            problems.append(Problem("applicability", f"{field} does not apply: it must be null"))
    asked = "abstention_classification" in applicable
    if asked and out.abstention_classification == "not_applicable":
        problems.append(
            Problem("applicability", "abstention_classification applies: classify the answer")
        )
    if not asked and out.abstention_classification != "not_applicable":
        problems.append(
            Problem("applicability", "abstention_classification must be not_applicable")
        )
    if len(out.reason) > REASON_MAX_CHARS:
        problems.append(Problem("length", f"reason must be at most {REASON_MAX_CHARS} characters"))
    return problems


def check_citation(
    out: CitationJudgment, *, question_id: str, sentence_index: int, chunk_ids: list[str]
) -> list[Problem]:
    """Completeness (one label per cited passage) and consistency between the sentence
    label and the per-citation labels."""
    problems: list[Problem] = []
    if out.question_id != question_id:
        problems.append(Problem("completeness", f"question_id must be {question_id!r}"))
    if out.sentence_index != sentence_index:
        problems.append(Problem("completeness", f"sentence_index must be {sentence_index}"))
    got = [c.chunk_id for c in out.citations]
    if sorted(got) != sorted(chunk_ids) or len(set(got)) != len(got):
        problems.append(
            Problem(
                "completeness",
                "citations: exactly one entry for each cited passage: " + ", ".join(chunk_ids),
            )
        )
        return problems  # consistency needs a complete set
    labels = [c.support for c in out.citations]
    if out.support in ("full", "partial") and not any(x in ("full", "partial") for x in labels):
        problems.append(
            Problem(
                "consistency",
                f"the sentence is labelled {out.support}, but no cited passage supports any of it",
            )
        )
    if len(labels) == 1 and labels[0] != out.support:
        problems.append(
            Problem(
                "consistency",
                "with a single cited passage, the sentence label must equal that passage's label",
            )
        )
    return problems


def feedback(problems: list[Problem]) -> str:
    """The retry message: what the automatic checks rejected."""
    lines = ["Your previous output was rejected by automatic checks:"]
    lines += [f"- {p.message}" for p in problems]
    lines.append("Return a corrected output in the same JSON format, following every rule.")
    return "\n".join(lines)
