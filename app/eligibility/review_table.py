"""One-page review table per scheme, generated from the rule file.

    python -m app.eligibility.review_table          # write data/rules/review/<scheme>.md
    python -m app.eligibility.review_table --check  # exit 1 if a table is out of date

Interpreted rows come first: every blocked leaf, and every condition whose passage had to be
read one way or another.
"""

import sys
from collections.abc import Iterable
from pathlib import Path

from app.eligibility.loader import DATA_DIR, parse_rules
from app.eligibility.schema import Leaf, RuleFile, Source
from ingestion.sources import SCHEME_NAMES

REVIEW_DIR = "review"


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _clauses(sources: list[Source]) -> str:
    return "; ".join(_unique(s.clause for s in sources))


def _pages(sources: list[Source]) -> str:
    return ", ".join(
        _unique(
            str(s.page) if s.printed_page is None else f"{s.page} ({s.printed_page})"
            for s in sources
        )
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _row(*cells: str) -> str:
    return "| " + " | ".join(map(_cell, cells)) + " |"


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    return [_row(*header), "|" + "---|" * len(header), *(_row(*r) for r in rows)]


def interpreted(leaf: Leaf) -> bool:
    return leaf.interpretation is not None


def render(rules: RuleFile) -> str:
    leaves = rules.all_leaves()
    unclear = [x for x in leaves if interpreted(x)]
    plain = [x for x in leaves if not interpreted(x)]
    printed = any(s.printed_page is not None for x in leaves for s in x.sources)
    page = "Page (printed)" if printed else "Page"
    documents = ", ".join(f"`{d.doc_id}` v{d.version}" for d in rules.documents)
    lines = [
        f"# {SCHEME_NAMES[rules.scheme_id]}: rules",
        "",
        f"Source: {documents}. Pages are PDF pages. Generated from the rule file; do not edit.",
        "",
    ]
    if rules.coverage == "exclusions_only":
        lines += [
            "The indexed document lists exclusions only, so the result is never "
            '"eligible": either "likely excluded" or "unknown".',
            "",
        ]
    lines += [f"## Interpreted rows ({len(unclear)})", ""]
    lines += _table(
        ["ID", "Rule", "How the text was read", "Clause", page],
        (
            [x.id, x.text, x.interpretation or "", _clauses(x.sources), _pages(x.sources)]
            for x in unclear
        ),
    )
    lines += ["", f"## Rows taken directly from the text ({len(plain)})", ""]
    lines += _table(
        ["ID", "Rule", "Clause", page],
        ([x.id, x.text, _clauses(x.sources), _pages(x.sources)] for x in plain),
    )
    if rules.caveats:
        lines += ["", f"## Notes shown with every result, not rules ({len(rules.caveats)})", ""]
        lines += _table(
            ["ID", "Note", "Clause", page],
            ([c.id, c.text, _clauses(c.sources), _pages(c.sources)] for c in rules.caveats),
        )
    if rules.not_covered:
        lines += ["", "Not covered: " + "; ".join(rules.not_covered) + "."]
    return "\n".join(lines) + "\n"


def table_path(scheme_id: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "rules" / REVIEW_DIR / f"{scheme_id}.md"


def main(argv: list[str]) -> int:
    stale = 0
    for path in sorted((DATA_DIR / "rules").glob("pm*.json")):
        rules = parse_rules(path)
        out, text = table_path(rules.scheme_id), render(rules)
        current = out.read_text(encoding="utf-8") if out.exists() else None
        if current == text:
            print(f"{out.name}: up to date")
        elif "--check" in argv:
            print(f"{out.name}: out of date")
            stale += 1
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8", newline="\n")
            print(f"{out.name}: written")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
