from pathlib import Path

import pytest

from app.config import PROJECT_ROOT
from ingestion.sources import COLUMNS, SourcesError, load_sources

HEADER = ",".join(COLUMNS)
GOOD_ROW = (
    "doc_a,pm_kisan,Test Doc A,https://example.gov.in/a.pdf,guideline,true,false,approved,some note"
)


def write_csv(tmp_path: Path, *rows: str, header: str = HEADER) -> Path:
    path = tmp_path / "sources.csv"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_valid_file_loads(tmp_path: Path) -> None:
    (record,) = load_sources(write_csv(tmp_path, GOOD_ROW))
    assert record.doc_id == "doc_a"
    assert record.expect_tables is True and record.ocr is False
    assert record.raw_path(tmp_path) == tmp_path / "pm_kisan" / "doc_a.pdf"


def test_empty_ocr_defaults_to_false(tmp_path: Path) -> None:
    row = "doc_a,pmay_u,Test Doc A,https://example.gov.in/a.pdf,faq,false,,hold,"
    (record,) = load_sources(write_csv(tmp_path, row))
    assert record.ocr is False and record.status == "hold" and record.notes == ""


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (GOOD_ROW.replace("pm_kisan", "pmay"), "scheme_id"),  # rural/urban must be explicit
        (GOOD_ROW.replace("https://", "http://"), "https"),
        (GOOD_ROW.replace("guideline", "circular"), "doc_type"),
        (GOOD_ROW.replace(",approved,", ",indexed,"), "status"),
        (GOOD_ROW.replace("doc_a", "Doc-A"), "doc_id"),
    ],
)
def test_invalid_rows_are_rejected_with_line_numbers(
    tmp_path: Path, row: str, expected: str
) -> None:
    with pytest.raises(SourcesError, match=expected) as exc:
        load_sources(write_csv(tmp_path, row))
    assert "line 2" in str(exc.value)


def test_duplicate_doc_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourcesError, match="duplicate doc_id: doc_a"):
        load_sources(write_csv(tmp_path, GOOD_ROW, GOOD_ROW))


def test_wrong_columns_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourcesError, match="missing=\\['staleness_notice'\\]"):
        load_sources(
            write_csv(tmp_path, GOOD_ROW.rsplit(",", 1)[0], header=HEADER.rsplit(",", 1)[0])
        )


def test_project_sources_csv_is_valid() -> None:
    records = load_sources(PROJECT_ROOT / "data" / "sources.csv")
    assert {r.scheme_id for r in records} <= {"pm_kisan", "pm_jay", "pmay_g", "pmay_u"}


def test_staleness_notice_column_is_loaded(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "sources.csv"
    row = {c: "" for c in COLUMNS} | {
        "doc_id": "doc_a",
        "scheme_id": "pmay_u",
        "document_title": "Test",
        "source_url": "https://example.gov.in/a.pdf",
        "doc_type": "guideline",
        "expect_tables": "false",
        "status": "approved",
        "staleness_notice": "Test notice, with a comma; and more.",
    }
    import csv

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    (record,) = load_sources(path)
    assert record.staleness_notice == "Test notice, with a comma; and more."
