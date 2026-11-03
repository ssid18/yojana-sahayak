"""Per-run ingestion report: machine-readable JSON plus a readable markdown summary."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ingestion.quality_gate import GateResult

DocOutcome = Literal[
    "passed",
    "passed_with_warnings",
    "quarantined",
    "not_downloaded",
    "unchanged",
    "kept_previous_docling",  # re-parse was worse; the earlier Docling output was kept
]


class DocReport(BaseModel):
    doc_id: str
    scheme_id: str
    doc_type: str
    source_status: str  # approved | hold (from sources.csv)
    outcome: DocOutcome
    version: int | None = None
    content_hash: str | None = None
    download: dict[str, Any] | None = None
    pdf_metadata: dict[str, str] = {}
    parser_errors: list[str] = []
    gate: GateResult | None = None
    output_path: str | None = None
    elapsed_s: float | None = None
    note: str | None = None


class RunReport(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime
    command: str
    include_hold: bool = False
    thresholds: dict[str, Any]
    docs: list[DocReport]


def _issues(doc: DocReport) -> str:
    if doc.gate is None:
        return doc.note or ""
    codes = [f"**{i.code}**" for i in doc.gate.hard_failures] + [i.code for i in doc.gate.warnings]
    return ", ".join(codes)


TABLE_HEADER = [
    "| doc_id | scheme | outcome | parser | pages pdf/extracted | empty | tables | headings | chars/page | Devanagari | issues |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]


def _summary_rows(docs: list[DocReport]) -> list[str]:
    rows = []
    for d in docs:
        m = d.gate.metrics if d.gate else {}
        rows.append(
            f"| {d.doc_id} | {d.scheme_id} | {d.outcome} | {m.get('parser', '—')} "
            f"| {m.get('pdf_page_count', '—')}/{m.get('extracted_page_count', '—')} "
            f"| {len(m.get('empty_pages', [])) if m else '—'} | {m.get('table_count', '—')} "
            f"| {m.get('heading_count', '—')} | {m.get('avg_chars_per_page', '—')} "
            f"| {m.get('devanagari_share', '—')} | {_issues(d)} |"
        )
    return rows


def render_markdown(report: RunReport) -> str:
    approved = [d for d in report.docs if d.source_status == "approved"]
    held = [d for d in report.docs if d.source_status != "approved"]
    lines = [
        f"# Ingestion report `{report.run_id}`",
        "",
        f"- Command: `{report.command}`",
        f"- Started: {report.started_at.isoformat()} — finished: {report.finished_at.isoformat()}",
        f"- Held documents included: {'yes (review only)' if report.include_hold else 'no'}",
        f"- Thresholds: {report.thresholds}",
        "",
        "Hard failures are **bold**; other codes are warnings.",
        "",
        f"## Approved documents ({len(approved)}) — eligible for indexing after review",
        "",
        *TABLE_HEADER,
        *_summary_rows(approved),
    ]
    if held:
        lines += [
            "",
            f"## Held documents ({len(held)}) — review only, never indexed while on hold",
            "",
            *TABLE_HEADER,
            *_summary_rows(held),
        ]

    lines += ["", "## Details", ""]
    for d in report.docs:
        lines.append(f"### {d.doc_id}{'' if d.source_status == 'approved' else ' (HOLD)'}")
        lines.append(
            f"- Outcome: {d.outcome} (version {d.version}, sources.csv status: {d.source_status})"
        )
        if d.download:
            lines.append(
                f"- Downloaded: {d.download.get('downloaded_at')} via {d.download.get('method')}; "
                f"final URL: {d.download.get('final_url')}"
            )
        if d.pdf_metadata:
            keys = ("title", "author", "creationDate", "modDate", "producer")
            shown = {k: d.pdf_metadata[k] for k in keys if k in d.pdf_metadata}
            lines.append(f"- PDF metadata: {shown}")
        if d.parser_errors:
            lines.append(f"- Parser errors: {' | '.join(d.parser_errors)}")
        if d.gate:
            for issue in d.gate.hard_failures:
                lines.append(f"- HARD `{issue.code}`: {issue.message}")
            for issue in d.gate.warnings:
                lines.append(f"- warning `{issue.code}`: {issue.message}")
        if d.note:
            lines.append(f"- Note: {d.note}")
        if d.output_path:
            lines.append(f"- Output: `{d.output_path}`")
        lines.append("")
    return "\n".join(lines)


def write_report(report: RunReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"ingest_{report.run_id}.json"
    md_path = reports_dir / f"ingest_{report.run_id}.md"
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def latest_report(reports_dir: Path) -> Path | None:
    reports = sorted(reports_dir.glob("ingest_*.json"))
    return reports[-1] if reports else None
