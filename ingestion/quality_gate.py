"""Ingestion quality gate (context.md §7).

Every check is an explicit function returning (hard_failures, warnings). A document
passes only if there are no hard failures; warnings are indexed but reported.
"""

import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, Field

from app.config import Settings
from ingestion.parse import ParseOutcome
from ingestion.sources import SourceRecord

REQUIRED_METADATA = (
    "doc_id",
    "scheme_id",
    "version",
    "source_url",
    "downloaded_at",
    "content_hash",
)


class Issue(BaseModel):
    code: str
    message: str


class GateThresholds(BaseModel):
    empty_page_min_chars: int
    max_empty_page_ratio: float
    min_chars_per_page: int
    hindi_only_ratio: float
    bilingual_ratio: float

    @classmethod
    def from_settings(cls, s: Settings) -> "GateThresholds":
        return cls(
            empty_page_min_chars=s.gate_empty_page_min_chars,
            max_empty_page_ratio=s.gate_max_empty_page_ratio,
            min_chars_per_page=s.gate_min_chars_per_page,
            hindi_only_ratio=s.gate_hindi_only_ratio,
            bilingual_ratio=s.gate_bilingual_ratio,
        )


class GateContext(BaseModel):
    """Everything the gate needs besides the parse outcome."""

    source: SourceRecord
    metadata: dict[str, Any]  # REQUIRED_METADATA values for this document version
    other_owners_of_hash: set[str] = Field(default_factory=set)  # other doc_ids, same bytes
    thresholds: GateThresholds


class GateResult(BaseModel):
    doc_id: str
    passed: bool
    hard_failures: list[Issue]
    warnings: list[Issue]
    metrics: dict[str, Any]


Findings = tuple[list[Issue], list[Issue]]  # (hard failures, warnings)
NO_FINDINGS: Findings = ([], [])


# ---------------------------------------------------------------- helpers


def _scan_hint(ctx: GateContext) -> str:
    if ctx.source.ocr:
        return " OCR was enabled for this document and did not produce usable text."
    return " The document may be scanned; if so, set ocr=true in sources.csv and re-run."


def _is_devanagari(ch: str) -> bool:
    # Letters *and* vowel signs/marks: matras are category M, not L, so isalpha() misses them.
    return "ऀ" <= ch <= "ॿ" and unicodedata.category(ch)[0] in "LM"


def language_shares(text: str) -> tuple[float, int]:
    """Share of Devanagari characters among Devanagari + other letters, and that total."""
    devanagari = sum(1 for ch in text if _is_devanagari(ch))
    other_letters = sum(1 for ch in text if ch.isalpha() and not _is_devanagari(ch))
    total = devanagari + other_letters
    return (devanagari / total if total else 0.0), total


def compute_metrics(outcome: ParseOutcome, t: GateThresholds) -> dict[str, Any]:
    doc = outcome.document
    if doc is None:
        return {"pdf_page_count": outcome.pdf_page_count}
    chars = [p.char_count() for p in doc.pages]
    empty_pages = [
        p.page_no for p, c in zip(doc.pages, chars, strict=True) if c < t.empty_page_min_chars
    ]
    devanagari_share, letters = language_shares(doc.all_text())
    return {
        "parser": doc.parser,
        "pdf_page_count": doc.pdf_page_count,
        "extracted_page_count": len(doc.pages),
        "empty_pages": empty_pages,
        "empty_page_ratio": round(len(empty_pages) / len(doc.pages), 3) if doc.pages else 1.0,
        "total_chars": sum(chars),
        "avg_chars_per_page": round(sum(chars) / doc.pdf_page_count) if doc.pdf_page_count else 0,
        "table_count": doc.table_count,
        "heading_count": doc.heading_count,
        "devanagari_share": round(devanagari_share, 3),
        "letters": letters,
    }


# ---------------------------------------------------------------- checks


def check_parse_completed(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None:
        detail = " | ".join(outcome.errors) or "unknown error"
        return [Issue(code="parse_failed", message=f"All parsers failed: {detail}")], []
    return NO_FINDINGS


def check_parser_fallback(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document and outcome.document.parser == "pymupdf":
        why = " | ".join(outcome.errors) or "Docling not configured"
        return [], [
            Issue(
                code="fallback_parser", message=f"PyMuPDF fallback used instead of Docling ({why})."
            )
        ]
    return NO_FINDINGS


def check_page_count(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None:
        return NO_FINDINGS
    if m["extracted_page_count"] != m["pdf_page_count"]:
        return [
            Issue(
                code="page_count_mismatch",
                message=f"Extracted {m['extracted_page_count']} pages, PDF has {m['pdf_page_count']}.",
            )
        ], []
    return NO_FINDINGS


def check_empty_pages(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None or not m["empty_pages"]:
        return NO_FINDINGS
    t = ctx.thresholds
    pages = m["empty_pages"]
    message = (
        f"{len(pages)} of {m['extracted_page_count']} pages have < {t.empty_page_min_chars} "
        f"characters (pages {pages[:20]}{'…' if len(pages) > 20 else ''})."
    )
    if m["empty_page_ratio"] > t.max_empty_page_ratio:
        return [
            Issue(
                code="too_many_empty_pages",
                message=f"{message} Allowed share is {t.max_empty_page_ratio:.0%}.{_scan_hint(ctx)}",
            )
        ], []
    return [], [Issue(code="some_empty_pages", message=message)]


def check_text_length(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None:
        return NO_FINDINGS
    minimum = ctx.thresholds.min_chars_per_page
    if m["avg_chars_per_page"] < minimum:
        return [
            Issue(
                code="text_too_short",
                message=f"Average {m['avg_chars_per_page']} characters per page (minimum {minimum}).{_scan_hint(ctx)}",
            )
        ], []
    return NO_FINDINGS


def check_language(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None or not m["letters"]:
        return NO_FINDINGS
    t, share = ctx.thresholds, m["devanagari_share"]
    if share >= t.hindi_only_ratio:
        return [
            Issue(
                code="not_english",
                message=f"{share:.0%} of letters are Devanagari; Hindi-only documents are excluded in week 1.",
            )
        ], []
    if share >= t.bilingual_ratio:
        return [], [
            Issue(
                code="bilingual",
                message=f"{share:.0%} of letters are Devanagari. Check by hand that the English text is complete.",
            )
        ]
    return NO_FINDINGS


def check_tables(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if outcome.document is None:
        return NO_FINDINGS
    if ctx.source.expect_tables and m["table_count"] == 0:
        return [], [
            Issue(
                code="no_tables_found",
                message="expect_tables=true but no tables were detected. Review by hand.",
            )
        ]
    return NO_FINDINGS


def check_metadata(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    missing = [f for f in REQUIRED_METADATA if ctx.metadata.get(f) in (None, "")]
    if missing:
        return [
            Issue(
                code="missing_metadata", message=f"Required metadata missing: {', '.join(missing)}."
            )
        ], []
    return NO_FINDINGS


def check_duplicate(outcome: ParseOutcome, m: dict, ctx: GateContext) -> Findings:
    if ctx.other_owners_of_hash:
        others = ", ".join(sorted(ctx.other_owners_of_hash))
        return [
            Issue(
                code="duplicate_content",
                message=f"Same content_hash as doc_id(s) {others}. Flagged for human review; nothing was discarded.",
            )
        ], []
    return NO_FINDINGS


CHECKS: tuple[Callable[[ParseOutcome, dict, GateContext], Findings], ...] = (
    check_parse_completed,
    check_parser_fallback,
    check_page_count,
    check_empty_pages,
    check_text_length,
    check_language,
    check_tables,
    check_metadata,
    check_duplicate,
)


def run_gate(outcome: ParseOutcome, ctx: GateContext) -> GateResult:
    metrics = compute_metrics(outcome, ctx.thresholds)
    hard: list[Issue] = []
    warnings: list[Issue] = []
    for check in CHECKS:
        h, w = check(outcome, metrics, ctx)
        hard.extend(h)
        warnings.extend(w)
    return GateResult(
        doc_id=ctx.source.doc_id,
        passed=not hard,
        hard_failures=hard,
        warnings=warnings,
        metrics=metrics,
    )


def duplicate_owners(content_hash: str, doc_id: str, owners: Mapping[str, set[str]]) -> set[str]:
    return set(owners.get(content_hash, set())) - {doc_id}
