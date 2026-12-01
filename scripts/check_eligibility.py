"""Check eligibility for a scheme from the reviewed rules (developer CLI, offline).

    uv run python scripts/check_eligibility.py pm_kisan                   # asks questions
    uv run python scripts/check_eligibility.py pmay_u --path blc
    uv run python scripts/check_eligibility.py pmay_g --answers me.json   # no questions
    uv run python scripts/check_eligibility.py pm_kisan --questions       # what may be asked

No LLM, network or index. Answers stay in memory: they are never written, logged or printed.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.eligibility.attributes import REGISTRY, Attribute  # noqa: E402
from app.eligibility.engine import (  # noqa: E402
    AnswerError,
    Assessment,
    LeafResult,
    Outcome,
    PathResult,
    Verdict,
    Why,
    assess,
    parse_answers,
)
from app.eligibility.loader import RuleBook, RulesError, load_rules  # noqa: E402
from app.eligibility.schema import RuleFile, Source, comparison  # noqa: E402
from app.retrieval.schemes import SCHEME_LABELS  # noqa: E402

SCHEMES = ("pm_kisan", "pmay_u", "pmay_g")
MARKS = {
    Outcome.MET: "met",
    Outcome.NOT_MET: "NOT MET",
    Outcome.OPEN: "unknown",
    Outcome.NOT_APPLICABLE: "-",
}


class Stop(Exception):
    """The person ended the questions."""


# ---------------------------------------------------------------- output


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


def render_path(result: PathResult, rules: RuleFile, every_row: bool) -> list[str]:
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
            out += [f"    {REGISTRY[name].question}", f"         {name}"]
    if every_row:
        out += ["  Every condition:"]
        out += [
            f"    {x.id:<4} {MARKS[x.outcome]:<8} {x.text} [{where(x.sources)}]"
            for x in result.leaves
        ]
    return out


def render(
    assessment: Assessment, rules: RuleFile, *, path: str | None = None, every_row: bool = False
) -> str:
    out = ["=" * 78, SCHEME_LABELS[assessment.scheme_id]]
    out += [f"Source notice: {n}" for n in assessment.notices]
    for result in assessment.paths:
        if path in (None, result.path_id):
            out += ["", *render_path(result, rules, every_row)]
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


# ---------------------------------------------------------------- questions


def parse_reply(attribute: Attribute, reply: str) -> Any:
    """The answer a typed reply stands for; None for "cannot say". ValueError to ask again."""
    text = reply.strip().lower()
    if not text:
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
        raise ValueError(f"Please type a number from 1 to {len(attribute.options)}.")
    try:
        number = float(text.replace(",", "").removeprefix("rs").removeprefix(".").strip())
        attribute.parse(number)
    except ValueError:
        kind = "a whole number" if attribute.whole else "a number"
        raise ValueError(f"Please type {kind} of 0 or more.") from None
    return number


def prompt(attribute: Attribute) -> str:
    lines = [attribute.question]
    lines += [f"  {i}. {label}" for i, (_, label) in enumerate(attribute.options, 1)]
    hint = {"bool": "y / n", "enum": "number", "number": attribute.unit}[attribute.type]
    return "\n".join([*lines, f"[{hint}; Enter = cannot say; q = stop] "])


def ask_one(rules: RuleFile, name: str, answers: dict, read: Callable, say: Callable) -> Any:
    attribute = REGISTRY[name]
    while True:
        reply = read(prompt(attribute))
        if reply.strip().lower() in ("q", "quit"):
            raise Stop
        try:
            answer = parse_reply(attribute, reply)
            parse_answers(rules, {**answers, name: answer})
        except ValueError as exc:  # AnswerError is one; neither contains the answer
            say(str(exc))
            continue
        return answer


def dialogue(
    book: RuleBook, *, path: str | None, read: Callable[[str], str], say: Callable[[str], None]
) -> Assessment:
    """Ask, one at a time, only what could still change a verdict."""
    answers: dict[str, Any] = {}
    while True:
        result = assess(book.rules, answers, reviewed=book.reviewed, notices=book.notices)
        wanted = [n for p in result.paths if path in (None, p.path_id) for n in p.ask]
        if not wanted:
            return result
        try:
            answers[wanted[0]] = ask_one(book.rules, wanted[0], answers, read, say)
        except (Stop, EOFError, KeyboardInterrupt):
            return result


def load_answers(file: Path) -> dict[str, Any]:
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AnswerError(f"{file.name}: expected an object of attribute: value")
    return data


def main(argv: list[str], *, read: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(description="Check eligibility from the reviewed rules.")
    parser.add_argument("scheme", choices=SCHEMES)
    parser.add_argument("--path", help="one way to qualify only, e.g. blc, ahp, iss (PMAY-U)")
    parser.add_argument("--answers", type=Path, help="JSON file of answers; asks nothing")
    parser.add_argument("--questions", action="store_true", help="list the possible questions")
    parser.add_argument("--all", action="store_true", help="show every condition")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    try:
        book = load_rules(args.scheme)
        known = [p.id for p in book.rules.paths]
        if args.path is not None and args.path not in known:
            parser.error(f"--path must be one of {', '.join(known)}")
        if args.questions:
            print(questions(book.rules))
            return 0
        if args.answers:
            result = assess(
                book.rules,
                load_answers(args.answers),
                reviewed=book.reviewed,
                notices=book.notices,
            )
        else:
            result = dialogue(book, path=args.path, read=read, say=print)
    except (RulesError, AnswerError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError):
        print(f"Error: cannot read {args.answers} as JSON", file=sys.stderr)
        return 1
    if args.json:
        print(as_json(result, book.rules, args.path))
    else:
        print(render(result, book.rules, path=args.path, every_row=args.all))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
