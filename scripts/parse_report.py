"""Summarise the latest ingestion report, or inspect a parsed document.

uv run python scripts/parse_report.py                       # per-doc summary
uv run python scripts/parse_report.py --report <path.json>  # a specific run
uv run python scripts/parse_report.py --outline <doc_id>    # headings with pages
uv run python scripts/parse_report.py --page <doc_id> <n>   # blocks on page n
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from ingestion.parse import ParsedDocument  # noqa: E402
from ingestion.report import RunReport, latest_report  # noqa: E402


def summary(report: RunReport) -> None:
    held_note = "held documents included (review only)" if report.include_hold else "approved only"
    print(f"Run {report.run_id} ({report.command}; {held_note})\n")
    header = f"{'doc_id':45} {'status':8} {'outcome':22} {'parser':8} {'pages':>9} {'chunks':>7} {'tables':>6}  issues"
    print(header)
    print("-" * len(header))
    # Approved first, then held, so the two groups are never interleaved.
    for d in sorted(report.docs, key=lambda d: d.source_status != "approved"):
        m = d.gate.metrics if d.gate else {}
        pages = f"{m.get('pdf_page_count', '-')}/{m.get('extracted_page_count', '-')}"
        hard = [f"HARD:{i.code}" for i in d.gate.hard_failures] if d.gate else []
        warn = [i.code for i in d.gate.warnings] if d.gate else []
        # chunks are produced in step 3
        print(
            f"{d.doc_id:45} {d.source_status:8} {d.outcome:22} {m.get('parser', '-'):8} {pages:>9} {'-':>7} "
            f"{m.get('table_count', '-')!s:>6}  {', '.join(hard + warn) or d.note or ''}"
        )


def load_parsed(doc_id: str) -> ParsedDocument:
    settings = get_settings()
    for root in (settings.processed_dir, settings.quarantine_dir):
        candidates = sorted((root / doc_id).glob("v*/parsed.json"))
        if candidates:
            return ParsedDocument.model_validate_json(candidates[-1].read_text(encoding="utf-8"))
    raise SystemExit(f"No parsed output for {doc_id}")


def outline(doc_id: str) -> None:
    doc = load_parsed(doc_id)
    for page in doc.pages:
        for block in page.blocks:
            if block.kind == "heading":
                indent = "  " * max((block.level or 1) - 1, 0)
                print(f"p.{block.page_no:<4} {indent}{block.text[:100]}")


def show_page(doc_id: str, page_no: int) -> None:
    doc = load_parsed(doc_id)
    page = next((p for p in doc.pages if p.page_no == page_no), None)
    if page is None:
        raise SystemExit(f"{doc_id} has no page {page_no}")
    for block in page.blocks:
        print(f"[{block.kind}] {block.text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--outline", metavar="DOC_ID")
    parser.add_argument("--page", nargs=2, metavar=("DOC_ID", "N"))
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    if args.outline:
        return outline(args.outline)
    if args.page:
        return show_page(args.page[0], int(args.page[1]))

    path = args.report or latest_report(get_settings().reports_dir)
    if path is None:
        raise SystemExit("No ingestion reports yet. Run: python -m ingestion.run parse")
    summary(RunReport.model_validate(json.loads(path.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
