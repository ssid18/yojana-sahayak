"""Eligibility results as text, and the follow-up questions with the replies they accept.

Shared by the developer CLI (`scripts/check_eligibility.py`) and the chat. Replies are read
by code only. Nothing here stores, logs or prints an answer.
"""

import json
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

from app.eligibility.attributes import REGISTRY, STATES, Attribute
from app.eligibility.engine import (
    Assessment,
    LeafResult,
    Outcome,
    PathResult,
    Verdict,
    Why,
    assess,
    parse_answers,
)
from app.eligibility.loader import RuleBook
from app.eligibility.schema import RuleFile, Source, comparison
from app.retrieval.schemes import SCHEME_LABELS

SCHEMES = ("pm_kisan", "pmay_u", "pmay_g")  # schemes with reviewed rules
MARKS = {
    Outcome.MET: "met",
    Outcome.NOT_MET: "NOT MET",
    Outcome.OPEN: "unknown",
    Outcome.NOT_APPLICABLE: "-",
}

# ---------------------------------------------------------------- results


def where(sources: tuple[Source, ...]) -> str:
    """Clauses with their pages: "cl. 5.2 (p.3); cl. 5.3.3(i) (p.4)"."""
    pages: dict[str, list[str]] = {}
    for s in sources:
        page = f"p.{s.page}" if s.printed_page is None else f"p.{s.page}, printed {s.printed_page}"
        if page not in pages.setdefault(s.clause, []):
            pages[s.clause].append(page)
    named = ((c if c[0].isalpha() else f"cl. {c}", p) for c, p in pages.items())
    return "; ".join(f"{clause} ({', '.join(p)})" for clause, p in named)


def headline(result: PathResult, rules: RuleFile) -> str:
    if rules.coverage == "exclusions_only":
        if result.verdict is Verdict.LIKELY_NOT_ELIGIBLE:
            return "LIKELY EXCLUDED"
        if result.no_exclusion_applies:
            return "UNKNOWN: no listed exclusion applies. This does not mean eligible."
    return result.verdict.value.upper()


def row(leaf: LeafResult) -> list[str]:
    lines = [f"    {leaf.id:<4} {leaf.text}", f"         {where(leaf.sources)}"]
    if leaf.why is Why.UNSETTLED:
        lines.append(f"         Why unknown: {leaf.note}")
    elif leaf.why is not None:
        lines.append(f"         Why unknown: {leaf.why.value}.")
    return lines


def render_path(
    result: PathResult, rules: RuleFile, every_row: bool, names: bool = True
) -> list[str]:
    by_id = {x.id: x for x in result.leaves}
    out = [f"{result.label}: {headline(result, rules)}"]
    if result.deciding:
        out += ["  Because:"]
        for leaf_id in result.deciding:
            # a blocked row that does not apply decides nothing by itself
            if by_id[leaf_id].outcome is not Outcome.NOT_APPLICABLE:
                out += row(by_id[leaf_id])
    # Rows that are only waiting for an answer are covered by the questions below.
    unsettled = [by_id[i] for i in result.holding_open if by_id[i].why is not Why.NOT_ANSWERED]
    if unsettled:
        out += ["  Cannot be settled:"]
        for leaf in unsettled:
            out += row(leaf)
    if result.ask:
        out += ["  Answers that could still change this:"]
        for name in result.ask:
            out += [f"    {REGISTRY[name].question}"] + ([f"         {name}"] if names else [])
    if every_row:
        out += ["  Every condition:"]
        out += [
            f"    {x.id:<4} {MARKS[x.outcome]:<8} {x.text} [{where(x.sources)}]"
            for x in result.leaves
        ]
    return out


def render(
    assessment: Assessment,
    rules: RuleFile,
    *,
    path: str | None = None,
    every_row: bool = False,
    banner: bool = True,
    names: bool = True,
) -> str:
    """The result as text. `names`: show attribute names (for writing an answers file)."""
    out = (["=" * 78] if banner else []) + [SCHEME_LABELS[assessment.scheme_id]]
    out += [f"Source notice: {n}" for n in assessment.notices]
    for result in assessment.paths:
        if path in (None, result.path_id):
            out += ["", *render_path(result, rules, every_row, names)]
    if assessment.caveats:
        out += ["", "Also note:"]
        out += [f"  {c.text} [{where(tuple(c.sources))}]" for c in assessment.caveats]
    out += [f"Not checked: {x}" for x in assessment.not_covered]
    return "\n".join([*out, "", assessment.closing])


def as_json(assessment: Assessment, rules: RuleFile, path: str | None) -> str:
    """The result without the answers."""
    data = {
        "scheme_id": assessment.scheme_id,
        "notices": list(assessment.notices),
        "paths": [
            {
                "path_id": p.path_id,
                "verdict": p.verdict.value,
                "headline": headline(p, rules),
                "no_exclusion_applies": p.no_exclusion_applies,
                "ask": list(p.ask),
                "deciding": list(p.deciding),
                "holding_open": list(p.holding_open),
                "conditions": [
                    {
                        "id": x.id,
                        "text": x.text,
                        "outcome": x.outcome.value,
                        "why": x.why.value if x.why else None,
                        "sources": [
                            {"doc_id": s.doc_id, "clause": s.clause, "page": s.page}
                            for s in x.sources
                        ],
                    }
                    for x in p.leaves
                ],
            }
            for p in assessment.paths
            if path in (None, p.path_id)
        ],
        "notes": [c.text for c in assessment.caveats],
        "not_covered": list(assessment.not_covered),
        "closing": assessment.closing,
    }
    return json.dumps(data, indent=2, ensure_ascii=False)


def questions(rules: RuleFile) -> str:
    """Every attribute of the scheme with its question, for writing an answers file."""
    names = dict.fromkeys(t.field for t in map(comparison, rules.all_leaves()) if t is not None)
    out = []
    for name in names:
        a = REGISTRY[name]
        kind = {
            "bool": "true / false",
            "number": f"number ({a.unit})",
            "enum": " | ".join(a.values),
        }[a.type]
        out += [f"{name}: {kind}", f"    {a.question}  [about: {a.covers}]"]
    return "\n".join(out)


# ---------------------------------------------------------------- questions and replies

CANNOT_SAY = frozenset({"skip", "don't know", "don’t know", "dont know", "not sure"})
_MULTIPLIERS = {
    **dict.fromkeys(("lakh", "lakhs", "lac", "lacs"), 10**5),
    **dict.fromkeys(("crore", "crores", "cr"), 10**7),
}
_NUMBER = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(.*)")


def is_state(attribute: Attribute) -> bool:
    return attribute.type == "enum" and attribute.values == STATES


def hint(attribute: Attribute) -> str:
    if attribute.type == "enum":
        return "number or name" if is_state(attribute) else "number"
    return {"bool": "y / n", "number": attribute.unit}[attribute.type]


def question_lines(attribute: Attribute) -> list[str]:
    return [
        attribute.question,
        *(f"  {i}. {label}" for i, (_, label) in enumerate(attribute.options, 1)),
    ]


def chat_prompt(attribute: Attribute) -> str:
    return "\n".join([*question_lines(attribute), f"[{hint(attribute)}]"])


def _state(text: str) -> str | None:
    """A State or UT typed by name: the full name, or the start of only one (3+ letters)."""
    text = " ".join(text.replace("&", " and ").split()).rstrip(".")
    exact = [s for s in STATES if s.lower() == text]
    starts = [s for s in STATES if s.lower().startswith(text)] if len(text) >= 3 else []
    found = exact or starts
    return found[0] if len(found) == 1 else None


def _number(attribute: Attribute, text: str) -> Decimal | None:
    """'2500', 'Rs. 2,500', '₹2,500', '3 lakh', '2.5 acres'. None if not a number like that."""
    match = _NUMBER.fullmatch(text)
    if match is None:
        return None
    try:
        number = Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None
    words = match.group(2).split()
    rupees = "rupees" in attribute.unit
    if words and words[0] in _MULTIPLIERS:
        if not rupees:
            return None
        number *= _MULTIPLIERS[words.pop(0)]
    allowed = set(attribute.unit.split()) | ({"rs", "inr"} if rupees else set())
    return number if all(w in allowed for w in words) else None


def parse_reply(attribute: Attribute, reply: str) -> Any:
    """The answer a typed reply stands for; None for "cannot say". ValueError to ask again."""
    text = reply.strip().lower()
    if not text or text in CANNOT_SAY:
        return None
    if attribute.type == "bool":
        if text in ("y", "yes"):
            return True
        if text in ("n", "no"):
            return False
        raise ValueError("Please type y or n.")
    if attribute.type == "enum":
        if text.isdecimal() and 1 <= int(text) <= len(attribute.options):
            return attribute.values[int(text) - 1]
        if is_state(attribute) and (state := _state(text)) is not None:
            return state
        raise ValueError(f"Please type a number from 1 to {len(attribute.options)}.")
    number = _number(attribute, text)
    try:
        attribute.parse(number)  # None is refused too
    except ValueError:
        kind = "a whole number" if attribute.whole else "a number"
        raise ValueError(f"Please type {kind} of 0 or more.") from None
    return number


def read_reply(rules: RuleFile, name: str, answers: Mapping[str, Any], reply: str) -> Any:
    """`parse_reply`, checked against the earlier answers (a part cannot exceed its total).
    ValueError, without the reply, to ask again."""
    answer = parse_reply(REGISTRY[name], reply)
    parse_answers(rules, {**answers, name: answer})  # AnswerError is a ValueError
    return answer


def next_question(
    book: RuleBook, answers: Mapping[str, Any], path: str | None = None
) -> tuple[Assessment, str | None]:
    """The result so far, and the next question that could still change it (None: done)."""
    result = assess(book.rules, answers, reviewed=book.reviewed, notices=book.notices)
    wanted = [n for p in result.paths if path in (None, p.path_id) for n in p.ask]
    return result, (wanted[0] if wanted else None)
