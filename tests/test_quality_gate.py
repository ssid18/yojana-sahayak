from typing import Any

from ingestion.parse import Block, ParsedDocument, ParsedPage, ParseOutcome
from ingestion.quality_gate import GateContext, GateThresholds, duplicate_owners, run_gate
from ingestion.sources import SourceRecord

PAGE_TEXT = "Test Scheme Alpha is fictional. " * 10  # ~320 characters
THRESHOLDS = GateThresholds(
    empty_page_min_chars=20,
    max_empty_page_ratio=0.10,
    min_chars_per_page=200,
    hindi_only_ratio=0.5,
    bilingual_ratio=0.05,
)
METADATA = {
    "doc_id": "doc_a",
    "scheme_id": "pmay_u",
    "version": 1,
    "source_url": "https://example.gov.in/a.pdf",
    "downloaded_at": "2026-11-03T00:00:00+00:00",
    "content_hash": "abc",
}


def outcome(
    texts: list[str],
    parser: str = "docling",
    tables: int = 0,
    pdf_pages: int | None = None,
    errors: list[str] | None = None,
) -> ParseOutcome:
    pages = [
        ParsedPage(
            page_no=i + 1,
            blocks=[Block(kind="text", text=t, page_no=i + 1, page_end=i + 1)] if t else [],
        )
        for i, t in enumerate(texts)
    ]
    for i in range(tables):
        pages[0].blocks.append(
            Block(kind="table", text=f"| a | b |\n|---|---|\n| {i} | x |", page_no=1, page_end=1)
        )
    count = pdf_pages if pdf_pages is not None else len(texts)
    doc = ParsedDocument(doc_id="doc_a", parser=parser, pdf_page_count=count, pages=pages)
    return ParseOutcome(doc_id="doc_a", document=doc, pdf_page_count=count, errors=errors or [])


def context(
    expect_tables: bool = False,
    ocr: bool = False,
    metadata: dict[str, Any] | None = None,
    others: set[str] | None = None,
) -> GateContext:
    source = SourceRecord(
        doc_id="doc_a",
        scheme_id="pmay_u",
        document_title="Test Doc A",
        source_url="https://example.gov.in/a.pdf",
        doc_type="guideline",
        expect_tables=expect_tables,
        ocr=ocr,
        status="approved",
    )
    return GateContext(
        source=source,
        metadata=metadata if metadata is not None else METADATA,
        other_owners_of_hash=others or set(),
        thresholds=THRESHOLDS,
    )


def codes(result) -> tuple[list[str], list[str]]:  # noqa: ANN001
    return [i.code for i in result.hard_failures], [i.code for i in result.warnings]


def test_clean_document_passes_without_warnings() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 5), context())
    assert result.passed and codes(result) == ([], [])
    assert result.metrics["extracted_page_count"] == 5


def test_parse_failure_is_hard() -> None:
    failed = ParseOutcome(
        doc_id="doc_a", document=None, pdf_page_count=3, errors=["docling: boom", "pymupdf: boom"]
    )
    result = run_gate(failed, context())
    assert not result.passed and codes(result)[0] == ["parse_failed"]
    assert "docling: boom" in result.hard_failures[0].message


def test_fallback_parser_is_a_warning() -> None:
    result = run_gate(
        outcome([PAGE_TEXT] * 3, parser="pymupdf", errors=["docling: timeout"]), context()
    )
    assert result.passed and codes(result) == ([], ["fallback_parser"])
    assert "docling: timeout" in result.warnings[0].message


def test_page_count_mismatch_is_hard() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 3, pdf_pages=4), context())
    assert "page_count_mismatch" in codes(result)[0]


def test_too_many_empty_pages_is_hard_with_scan_hint() -> None:
    result = run_gate(outcome([PAGE_TEXT, "", "", PAGE_TEXT]), context())
    hard, _ = codes(result)
    assert "too_many_empty_pages" in hard
    message = next(i.message for i in result.hard_failures if i.code == "too_many_empty_pages")
    assert "pages [2, 3]" in message and "ocr=true" in message


def test_failed_ocr_is_reported_as_such() -> None:
    result = run_gate(outcome([PAGE_TEXT, "", "", PAGE_TEXT]), context(ocr=True))
    message = next(i.message for i in result.hard_failures if i.code == "too_many_empty_pages")
    assert "OCR was enabled" in message


def test_few_empty_pages_is_a_warning() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 11 + [""]), context())  # 1/12 < 10%
    assert result.passed and codes(result) == ([], ["some_empty_pages"])


def test_implausibly_short_text_is_hard() -> None:
    result = run_gate(outcome(["Only a short line of text here."] * 4), context())
    assert "text_too_short" in codes(result)[0]


def test_hindi_only_document_is_excluded() -> None:
    hindi = "यह एक काल्पनिक परीक्षण दस्तावेज़ है जिसमें कोई वास्तविक नियम नहीं है। " * 6
    result = run_gate(outcome([hindi] * 3), context())
    assert "not_english" in codes(result)[0]


def test_bilingual_document_is_a_warning() -> None:
    mixed = PAGE_TEXT + " यह एक काल्पनिक परीक्षण वाक्य है।" * 2  # roughly 15-20% Devanagari
    result = run_gate(outcome([mixed] * 3), context())
    assert result.passed and "bilingual" in codes(result)[1]


def test_expected_tables_missing_is_a_warning() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 3), context(expect_tables=True))
    assert result.passed and codes(result) == ([], ["no_tables_found"])


def test_expected_tables_present_passes() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 3, tables=2), context(expect_tables=True))
    assert codes(result) == ([], []) and result.metrics["table_count"] == 2


def test_missing_metadata_is_hard() -> None:
    incomplete = {**METADATA, "downloaded_at": "", "content_hash": None}
    result = run_gate(outcome([PAGE_TEXT] * 3), context(metadata=incomplete))
    assert codes(result)[0] == ["missing_metadata"]
    assert "downloaded_at, content_hash" in result.hard_failures[0].message


def test_duplicate_content_is_hard_and_flagged_for_review() -> None:
    result = run_gate(outcome([PAGE_TEXT] * 3), context(others={"doc_b"}))
    assert codes(result)[0] == ["duplicate_content"]
    assert (
        "doc_b" in result.hard_failures[0].message
        and "human review" in result.hard_failures[0].message
    )


def test_duplicate_owners_ignores_same_doc_id() -> None:
    owners = {"abc": {"doc_a"}, "def": {"doc_a", "doc_b"}}
    assert duplicate_owners("abc", "doc_a", owners) == set()
    assert duplicate_owners("def", "doc_a", owners) == {"doc_b"}
