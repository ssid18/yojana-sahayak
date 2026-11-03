"""Chunking dry run: load gate-approved parse output, chunk, validate, report.

No embedding model and no Qdrant are involved. Output per document:
data/processed/<doc_id>/v<N>/chunks_c<CHUNKER_VERSION>.json, plus a run report in
data/reports/chunk_<run_id>.{md,json}.
"""

import json
import statistics
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from app.config import Settings
from ingestion.chunk import CHUNKER_VERSION, Chunk, Normalization
from ingestion.download import load_meta, sha256_file
from ingestion.parse import ParsedDocument
from ingestion.report import DocReport
from ingestion.sources import SourceRecord

GATE_FILE = "gate.json"


class GatedInputError(Exception):
    pass


def load_gated(settings: Settings, record: SourceRecord) -> tuple[ParsedDocument, DocReport, Path]:
    """Latest parsed version that passed the gate for the exact file on disk."""
    gates = sorted(
        (settings.processed_dir / record.doc_id).glob(f"v*/{GATE_FILE}"),
        key=lambda p: int(p.parent.name[1:]),
    )
    if not gates:
        raise GatedInputError(
            f"{record.doc_id}: no passed parse output ({GATE_FILE}); run parse first"
        )
    gate_path = gates[-1]
    gate = DocReport.model_validate_json(gate_path.read_text(encoding="utf-8"))
    if gate.outcome not in ("passed", "passed_with_warnings"):
        raise GatedInputError(f"{record.doc_id}: gate outcome is {gate.outcome}")

    meta = load_meta(record, settings.raw_dir)
    raw = record.raw_path(settings.raw_dir)
    file_hash = sha256_file(raw) if raw.exists() else None
    if meta is None or not (gate.content_hash == file_hash == meta.content_hash):
        raise GatedInputError(f"{record.doc_id}: file changed since it was parsed; re-run parse")

    doc = ParsedDocument.model_validate_json(
        (gate_path.parent / "parsed.json").read_text(encoding="utf-8")
    )
    return doc, gate, gate_path.parent


def previous_stats(reports_dir: Path) -> tuple[str | None, dict[str, dict]]:
    """Per-document stats from the latest earlier chunk report, for before/after."""
    reports = sorted(reports_dir.glob("chunk_*.json"))
    if not reports:
        return None, {}
    data = json.loads(reports[-1].read_text(encoding="utf-8"))
    return data.get("run_id"), {d["doc_id"]: d for d in data.get("docs", [])}


def write_chunks(version_dir: Path, chunks: list[Chunk]) -> Path:
    path = version_dir / f"chunks_c{CHUNKER_VERSION}.json"
    path.write_text(
        json.dumps([c.model_dump() for c in chunks], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


# ---------------------------------------------------------------- stats & samples


class OverflowEntry(BaseModel):
    doc_id: str
    chunk_index: int
    section: str
    tokens: int
    over_by: int
    reason: str


class FoldEntry(BaseModel):
    doc_id: str
    chunk_index: int  # first chunk of the child section
    old_label: str
    new_label: str


def overflow_entries(chunks: list[Chunk], max_tokens: int) -> list[OverflowEntry]:
    return [
        OverflowEntry(
            doc_id=c.doc_id,
            chunk_index=c.chunk_index,
            section=c.section,
            tokens=c.token_count,
            over_by=c.token_count - max_tokens,
            reason=c.overflow_reason,
        )
        for c in chunks
        if c.overflow_reason
    ]


def fold_entries(chunks: list[Chunk]) -> list[FoldEntry]:
    entries: list[FoldEntry] = []
    seen: set[str] = set()
    for c in chunks:
        if c.folded_parent and c.folded_parent not in seen:
            seen.add(c.folded_parent)
            entries.append(
                FoldEntry(
                    doc_id=c.doc_id,
                    chunk_index=c.chunk_index,
                    old_label=c.section.removeprefix(f"{c.folded_parent} > "),
                    new_label=c.section,
                )
            )
    return entries


class DocChunkStats(BaseModel):
    doc_id: str
    scheme_id: str
    version: int
    parser: str
    pages: int
    chunks: int
    text_chunks: int
    table_chunks: int
    tables_in_source: int
    split_tables: int
    split_table_pieces: int
    oversized_rows: int
    sections: int
    tokens_min: int
    tokens_median: int
    tokens_p90: int
    tokens_max: int
    chunks_under_20_tokens: int
    merged_chunks: int = 0  # chunks built from several tiny sibling sections
    sections_merged: int = 0  # tiny sections absorbed into those chunks
    overflow_chunks: int = 0  # lists allowed past the budget (see overflow list)
    folded_parents: int = 0  # parent stubs folded into a child's label
    problems: list[str]
    chunks_file: str


def compute_stats(
    doc: ParsedDocument, version: int, chunks: list[Chunk], problems: list[str], chunks_file: str
) -> DocChunkStats:
    tokens = sorted(c.token_count for c in chunks) or [0]
    split = [c for c in chunks if c.table_part]
    under_20 = sum(1 for c in chunks if c.token_count < 20)
    return DocChunkStats(
        doc_id=doc.doc_id,
        scheme_id=chunks[0].scheme_id if chunks else "",
        version=version,
        parser=doc.parser,
        pages=doc.pdf_page_count,
        chunks=len(chunks),
        text_chunks=sum(1 for c in chunks if c.content_type == "text"),
        table_chunks=sum(1 for c in chunks if c.content_type == "table"),
        tables_in_source=doc.table_count,
        split_tables=sum(1 for c in split if c.table_part.startswith("1/")),
        split_table_pieces=len(split),
        oversized_rows=sum(1 for c in chunks if c.oversized_row),
        sections=len({c.section for c in chunks}),
        tokens_min=tokens[0],
        tokens_median=int(statistics.median(tokens)),
        tokens_p90=tokens[min(len(tokens) - 1, int(len(tokens) * 0.9))],
        tokens_max=tokens[-1],
        chunks_under_20_tokens=under_20,
        merged_chunks=sum(1 for c in chunks if c.merged_sections > 1),
        sections_merged=sum(c.merged_sections for c in chunks if c.merged_sections > 1),
        overflow_chunks=sum(1 for c in chunks if c.overflow_reason),
        folded_parents=len({c.folded_parent for c in chunks if c.folded_parent}),
        problems=problems,
        chunks_file=chunks_file,
    )


def _has_intro(c: Chunk) -> bool:
    return "\n\n" in c.text and not c.text.split("\n\n")[0].lstrip().startswith("|")


def _spread(items: list[Chunk], fractions: tuple[float, ...]) -> list[Chunk]:
    picked: list[Chunk] = []
    for f in fractions:
        if items:
            c = items[min(len(items) - 1, int(len(items) * f))]
            if c not in picked:
                picked.append(c)
    return picked


def pick_samples(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk], str]:
    """3 prose samples; 2 table samples (one a later piece of a split table, with intro
    if any) or, without tables, 2 more prose samples. Returns (prose, tables, note)."""
    # Prefer substantive prose for samples; tiny chunks are counted in the stats instead.
    all_prose = [c for c in chunks if c.content_type == "text"]
    prose = [c for c in all_prose if c.token_count >= 100] or all_prose
    tables = [c for c in chunks if c.content_type == "table"]
    prose_samples = _spread(prose, (1 / 6, 3 / 6, 5 / 6))
    if not tables:
        extra = [c for c in _spread(prose, (2 / 6, 4 / 6)) if c not in prose_samples]
        return (
            prose_samples + extra,
            [],
            "No parsed tables in this document; extra non-table chunks shown instead.",
        )

    whole = [c for c in tables if c.table_part is None]
    later_parts = [c for c in tables if c.table_part and not c.table_part.startswith("1/")]
    pick_whole = next((c for c in whole if _has_intro(c)), whole[0] if whole else None)
    pick_split = next(
        (c for c in later_parts if _has_intro(c)), later_parts[0] if later_parts else None
    )
    samples = [c for c in (pick_whole, pick_split) if c is not None]
    for c in tables:  # top up if one kind is missing
        if len(samples) >= 2:
            break
        if c not in samples:
            samples.append(c)
    note = ""
    if later_parts and not any(_has_intro(c) for c in later_parts):
        note = "No split table has a caption/intro line; split sample shown without one."
    return prose_samples, samples, note


# ---------------------------------------------------------------- rendering


def _render_chunk(c: Chunk) -> list[str]:
    flags = [c.content_type]
    if c.merged_sections > 1:
        flags.append(f"merged {c.merged_sections} sections")
    if c.table_part:
        flags.append(f"table part {c.table_part}")
    if c.oversized_row:
        flags.append("OVERSIZED ROW")
    if c.overflow_reason:
        flags.append(f"OVERFLOW: {c.overflow_reason}")
    pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"pp.{c.page_start}-{c.page_end}"
    return [
        f"#### chunk {c.chunk_index} · `{c.chunk_id}` · {pages} · {c.token_count} tokens · {', '.join(flags)}",
        "",
        f"**Context header:** `{c.context_header}`",
        "",
        "```text",
        c.text,
        "```",
        "",
    ]


def render_markdown(
    run_id: str,
    started: datetime,
    stats: list[DocChunkStats],
    samples: dict[str, tuple[list[Chunk], list[Chunk], str]],
    errors: list[str],
    settings_summary: dict,
    normalizations: list[Normalization] | None = None,
    previous: dict[str, dict] | None = None,
    previous_run_id: str | None = None,
    overflows: list[OverflowEntry] | None = None,
    folds: list[FoldEntry] | None = None,
) -> str:
    lines = [
        f"# Chunking dry run `{run_id}`",
        "",
        f"- Started: {started.isoformat()}",
        f"- Chunker version: {CHUNKER_VERSION}; settings: {settings_summary}",
        "- No embedding, no Qdrant writes.",
        "",
        "| doc_id | scheme | v | chunks | text | table | tables in source | split tables (pieces) | oversized rows | sections | merged chunks (sections) | folded stubs | over budget | tokens min/median/p90/max | < 20 tokens | problems |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in stats:
        lines.append(
            f"| {s.doc_id} | {s.scheme_id} | {s.version} | {s.chunks} | {s.text_chunks} | {s.table_chunks} "
            f"| {s.tables_in_source} | {s.split_tables} ({s.split_table_pieces}) | {s.oversized_rows} | {s.sections} "
            f"| {s.merged_chunks} ({s.sections_merged}) | {s.folded_parents} | {s.overflow_chunks} "
            f"| {s.tokens_min}/{s.tokens_median}/{s.tokens_p90}/{s.tokens_max} | {s.chunks_under_20_tokens} "
            f"| {len(s.problems) or 'none'} |"
        )
    if previous:
        lines += [
            "",
            f"## Before / after (before = run `{previous_run_id}`)",
            "",
            "| doc_id | chunks before → after | tokens min/median/p90/max before | after | < 20 tokens before → after |",
            "|---|---|---|---|---|",
        ]
        for s in stats:
            p = previous.get(s.doc_id)
            if p is None:
                continue
            lines.append(
                f"| {s.doc_id} | {p['chunks']} → {s.chunks} "
                f"| {p['tokens_min']}/{p['tokens_median']}/{p['tokens_p90']}/{p['tokens_max']} "
                f"| {s.tokens_min}/{s.tokens_median}/{s.tokens_p90}/{s.tokens_max} "
                f"| {p.get('chunks_under_20_tokens', '—')} → {s.chunks_under_20_tokens} |"
            )
    lines += ["", "## Over-budget chunks (lists kept whole)", ""]
    if overflows:
        lines += [
            "| doc_id | chunk | label | tokens | over by | reason |",
            "|---|---|---|---|---|---|",
            *[
                f"| {o.doc_id} | {o.chunk_index} | {o.section} | {o.tokens} | +{o.over_by} | {o.reason} |"
                for o in overflows
            ],
        ]
    else:
        lines.append("None.")
    lines += ["", "## Parent stubs folded into child labels", ""]
    if folds:
        lines += [
            "| doc_id | chunk | old label | new label |",
            "|---|---|---|---|",
            *[f"| {f.doc_id} | {f.chunk_index} | {f.old_label} | {f.new_label} |" for f in folds],
        ]
    else:
        lines.append("None.")
    lines += ["", "## Year-range normalizations", ""]
    if normalizations:
        lines += ["| doc_id | page | original | replacement | context |", "|---|---|---|---|---|"]
        lines += [
            f"| {n.doc_id} | {n.page_no} | `{n.original}` | `{n.replacement}` | {n.context} |"
            for n in normalizations
        ]
    else:
        lines.append("None.")
    if errors:
        lines += ["", "## Not chunked", "", *[f"- {e}" for e in errors]]
    for s in stats:
        prose, tables, note = samples[s.doc_id]
        lines += ["", f"## {s.doc_id}", ""]
        if s.problems:
            lines += ["**Problems:**", *[f"- {p}" for p in s.problems], ""]
        lines += ["### Prose samples", ""]
        for c in prose:
            lines += _render_chunk(c)
        lines += ["### Table samples", ""]
        if note:
            lines += [f"_{note}_", ""]
        for c in tables:
            lines += _render_chunk(c)
    return "\n".join(lines)
