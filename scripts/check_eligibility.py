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
from app.eligibility.engine import AnswerError, Assessment, assess  # noqa: E402
from app.eligibility.loader import RuleBook, RulesError, load_rules  # noqa: E402
from app.eligibility.report import (  # noqa: E402
    SCHEMES,
    as_json,
    hint,
    next_question,
    parse_reply,
    question_lines,
    questions,
    read_reply,
    render,
)
from app.eligibility.schema import RuleFile  # noqa: E402

__all__ = ["SCHEMES", "main", "parse_reply", "prompt"]


class Stop(Exception):
    """The person ended the questions."""


def prompt(attribute: Attribute) -> str:
    tail = f"[{hint(attribute)}; Enter = cannot say; q = stop] "
    return "\n".join([*question_lines(attribute), tail])


def ask_one(rules: RuleFile, name: str, answers: dict, read: Callable, say: Callable) -> Any:
    attribute = REGISTRY[name]
    while True:
        reply = read(prompt(attribute))
        if reply.strip().lower() in ("q", "quit"):
            raise Stop
        try:
            answer = read_reply(rules, name, answers, reply)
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
        result, name = next_question(book, answers, path)
        if name is None:
            return result
        try:
            answers[name] = ask_one(book.rules, name, answers, read, say)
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
