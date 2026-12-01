"""Record a person's review of a rule file. Run only after they have read the table.

    python -m app.eligibility.review_lock pm_kisan --reviewed-on 2026-01-31 [--except K3 K7]

Writes the fingerprints of the approved rows to `data/rules/reviews.json`. Any later change
to a row or to how rows are combined makes it unreviewed again (see `review.py`). Refuses a
table that is out of date, because then the reviewer read something else.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from app.eligibility.loader import DATA_DIR, REVIEWS_FILE, check_documents, parse_rules
from app.eligibility.review import approve, load_reviews, reviewed_ids
from app.eligibility.review_table import render, table_path


class LockError(ValueError):
    """The review cannot be recorded."""


def lock(
    scheme_id: str, *, reviewed_on: date, except_ids: frozenset[str], data_dir: Path = DATA_DIR
) -> tuple[int, int]:
    """Record the review; returns (approved rows, rows in the file)."""
    rules = parse_rules(data_dir / "rules" / f"{scheme_id}.json")
    check_documents(rules, data_dir)
    table = table_path(scheme_id, data_dir)
    if not table.is_file() or table.read_text(encoding="utf-8") != render(rules):
        raise LockError(f"{scheme_id}: the review table is out of date")
    ids = {x.id for x in rules.all_leaves()}
    if unknown := sorted(except_ids - ids):
        raise LockError(f"{scheme_id}: no such rows: {', '.join(unknown)}")
    path = data_dir / "rules" / REVIEWS_FILE
    reviews = load_reviews(path)
    reviews[scheme_id] = approve(rules, reviewed_on=reviewed_on, except_ids=except_ids)
    out = {s: r.model_dump(mode="json") for s, r in sorted(reviews.items())}
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return len(reviewed_ids(rules, reviews[scheme_id])), len(ids)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("scheme")
    parser.add_argument("--reviewed-on", type=date.fromisoformat, required=True)
    parser.add_argument("--except", dest="except_ids", nargs="*", default=[], metavar="ROW")
    args = parser.parse_args(argv)
    try:
        approved, total = lock(
            args.scheme, reviewed_on=args.reviewed_on, except_ids=frozenset(args.except_ids)
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"{args.scheme}: {approved} of {total} rows reviewed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
