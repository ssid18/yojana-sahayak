from pathlib import Path

from ingestion.parse import ParsedPage, parse_pdf, parse_with_pymupdf
from tests.helpers import FILLER, SAMPLE_TABLE, make_pdf

PYMUPDF_ONLY = (("pymupdf", parse_with_pymupdf),)


def failing_docling(path: Path, ocr: bool, timeout_s: float) -> list[ParsedPage]:
    raise RuntimeError("simulated docling failure")


def test_pymupdf_keeps_page_numbers_and_tables(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", [FILLER, FILLER, FILLER], table=SAMPLE_TABLE, table_page=1)

    outcome = parse_pdf(pdf, "doc", ocr=False, timeout_s=10, parsers=PYMUPDF_ONLY)

    doc = outcome.document
    assert doc is not None and doc.parser == "pymupdf"
    assert doc.pdf_page_count == 3
    assert [p.page_no for p in doc.pages] == [1, 2, 3]
    assert all(b.page_no == p.page_no for p in doc.pages for b in p.blocks)

    tables = [b for p in doc.pages for b in p.blocks if b.kind == "table"]
    assert len(tables) == 1 and tables[0].page_no == 2
    markdown = tables[0].text
    for row in SAMPLE_TABLE:
        assert all(cell in markdown for cell in row)
    # Table cells are not duplicated as loose text blocks.
    loose = " ".join(b.text for b in doc.pages[1].blocks if b.kind != "table")
    assert "Gamma" not in loose


def test_falls_back_to_pymupdf_when_docling_fails(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", [FILLER])

    outcome = parse_pdf(
        pdf,
        "doc",
        ocr=False,
        timeout_s=10,
        parsers=(("docling", failing_docling), ("pymupdf", parse_with_pymupdf)),
    )

    assert outcome.document is not None and outcome.document.parser == "pymupdf"
    assert outcome.errors == ["docling: RuntimeError: simulated docling failure"]


def test_all_parsers_failing_returns_no_document(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", [FILLER])

    outcome = parse_pdf(
        pdf, "doc", ocr=False, timeout_s=10, parsers=(("docling", failing_docling),)
    )

    assert outcome.document is None
    assert outcome.pdf_page_count == 1
    assert len(outcome.errors) == 1


def test_unreadable_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 truncated garbage")

    outcome = parse_pdf(bad, "bad", ocr=False, timeout_s=10, parsers=PYMUPDF_ONLY)

    assert outcome.document is None
    assert outcome.errors[0].startswith("cannot open PDF")
