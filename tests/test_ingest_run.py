"""parse -> gate -> outputs -> report, end to end on synthetic PDFs (PyMuPDF only)."""

import csv
import json
import shutil

import pytest

from app.config import Settings
from ingestion.download import register_manual
from ingestion.parse import parse_with_pymupdf
from ingestion.report import RunReport, render_markdown, write_report
from ingestion.run import cmd_parse, parse_documents, select_for_parse
from ingestion.sources import COLUMNS, SourceRecord
from tests.helpers import FILLER, SAMPLE_TABLE, make_pdf

PYMUPDF_ONLY = (("pymupdf", parse_with_pymupdf),)


def source(doc_id: str, expect_tables: bool = False) -> SourceRecord:
    return SourceRecord(
        doc_id=doc_id,
        scheme_id="pmay_u",
        document_title=f"Test {doc_id}",
        source_url=f"https://example.gov.in/{doc_id}.pdf",
        doc_type="guideline",
        expect_tables=expect_tables,
        status="approved",
    )


def add_doc(settings: Settings, record: SourceRecord, pages: list[list[str]], **kwargs) -> None:
    make_pdf(record.raw_path(settings.raw_dir), pages, **kwargs)
    register_manual(record, settings.raw_dir)


def test_good_document_is_kept_and_bad_document_quarantined(settings: Settings) -> None:
    good, blank = source("good", expect_tables=True), source("blank")
    add_doc(settings, good, [FILLER, FILLER], table=SAMPLE_TABLE)
    add_doc(settings, blank, [FILLER, [], [], []])

    reports = {r.doc_id: r for r in parse_documents(settings, [good, blank], PYMUPDF_ONLY)}

    assert reports["good"].outcome == "passed_with_warnings"  # warning: PyMuPDF fallback
    assert [i.code for i in reports["good"].gate.warnings] == ["fallback_parser"]
    assert (settings.processed_dir / "good" / "v1" / "parsed.json").exists()

    assert reports["blank"].outcome == "quarantined"
    quarantine = settings.quarantine_dir / "blank" / "v1"
    assert (quarantine / "blank.pdf").exists()
    reason = json.loads((quarantine / "reason.json").read_text(encoding="utf-8"))
    assert "too_many_empty_pages" in [i["code"] for i in reason["gate"]["hard_failures"]]
    assert not (settings.processed_dir / "blank").exists()  # never silently accepted


def test_same_bytes_under_two_doc_ids_are_both_flagged(settings: Settings) -> None:
    first, second = source("first"), source("second")
    add_doc(settings, first, [FILLER, FILLER])
    second.raw_path(settings.raw_dir).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(first.raw_path(settings.raw_dir), second.raw_path(settings.raw_dir))
    register_manual(second, settings.raw_dir)

    reports = parse_documents(settings, [first, second], PYMUPDF_ONLY)

    for report in reports:
        assert report.outcome == "quarantined"
        assert [i.code for i in report.gate.hard_failures] == ["duplicate_content"]
    # Nothing discarded: both originals are still in raw/.
    assert first.raw_path(settings.raw_dir).exists() and second.raw_path(settings.raw_dir).exists()


def test_file_changed_after_download_is_hard(settings: Settings) -> None:
    doc = source("changed")
    add_doc(settings, doc, [FILLER, FILLER])
    make_pdf(doc.raw_path(settings.raw_dir), [FILLER, FILLER, FILLER])  # overwritten afterwards

    (report,) = parse_documents(settings, [doc], PYMUPDF_ONLY)

    assert report.outcome == "quarantined"
    assert "file_changed_since_download" in [i.code for i in report.gate.hard_failures]


def test_missing_download_is_reported_not_parsed(settings: Settings) -> None:
    (report,) = parse_documents(settings, [source("absent")], PYMUPDF_ONLY)
    assert report.outcome == "not_downloaded" and report.gate is None


def test_report_files_are_written(settings: Settings) -> None:
    doc = source("good")
    add_doc(settings, doc, [FILLER, FILLER])
    docs = parse_documents(settings, [doc], PYMUPDF_ONLY)
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    report = RunReport(
        run_id="test", started_at=now, finished_at=now, command="parse", thresholds={}, docs=docs
    )

    json_path, md_path = write_report(report, settings.reports_dir)

    assert json.loads(json_path.read_text(encoding="utf-8"))["docs"][0]["doc_id"] == "good"
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Approved documents (1)" in markdown
    assert "| good | pmay_u | passed_with_warnings | pymupdf | 2/2 |" in markdown
    assert "## Held documents" not in markdown  # no held section when none were parsed
    assert markdown == render_markdown(report)


# ---------------------------------------------------------------- approved vs hold


def write_sources(settings: Settings, records: list[SourceRecord]) -> bytes:
    settings.sources_csv.parent.mkdir(parents=True, exist_ok=True)
    with settings.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow(
                {k: str(v).lower() if isinstance(v, bool) else v for k, v in r.model_dump().items()}
            )
    return settings.sources_csv.read_bytes()


def held(doc_id: str) -> SourceRecord:
    return source(doc_id).model_copy(update={"status": "hold"})


def test_parse_selects_approved_only_by_default() -> None:
    records = [source("a"), held("h")]
    assert [r.doc_id for r in select_for_parse(records, None, include_hold=False)] == ["a"]
    assert [r.doc_id for r in select_for_parse(records, None, include_hold=True)] == ["a", "h"]


def test_explicitly_requested_held_doc_needs_the_flag() -> None:
    with pytest.raises(SystemExit, match="On hold: h.*--include-hold"):
        select_for_parse([source("a"), held("h")], ["h"], include_hold=False)


def test_include_hold_reports_groups_separately_and_never_changes_status(
    settings: Settings,
) -> None:
    approved, on_hold = source("a"), held("h")
    before = write_sources(settings, [approved, on_hold])
    add_doc(settings, approved, [FILLER, FILLER])
    add_doc(settings, on_hold, [FILLER, FILLER])

    cmd_parse(
        settings, None, include_hold=True, command="parse --include-hold", parsers=PYMUPDF_ONLY
    )

    assert settings.sources_csv.read_bytes() == before  # status untouched
    (report_path,) = settings.reports_dir.glob("ingest_*.json")
    report = RunReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert report.include_hold is True
    assert {d.doc_id: d.source_status for d in report.docs} == {"a": "approved", "h": "hold"}
    markdown = render_markdown(report)
    approved_section, held_section = markdown.split("## Held documents (1)")
    assert "| a | pmay_u |" in approved_section and "| h | pmay_u |" not in approved_section
    assert "| h | pmay_u |" in held_section.split("## Details")[0]
    assert "### h (HOLD)" in markdown


# ---------------------------------------------------------------- keep a good Docling parse


def docling_named(path, ocr, timeout_s):  # noqa: ANN001, ANN201
    # Stands in for Docling in tests (no models): PyMuPDF output labelled "docling".
    return parse_with_pymupdf(path, ocr, timeout_s)


def docling_fails(path, ocr, timeout_s):  # noqa: ANN001, ANN201
    raise RuntimeError("simulated docling timeout")


DOCLING_OK = (("docling", docling_named),)
DOCLING_FALLS_BACK = (("docling", docling_fails), ("pymupdf", parse_with_pymupdf))
ALL_FAIL = (("docling", docling_fails),)


def _parsed(settings: Settings, doc_id: str) -> dict:
    return json.loads(
        (settings.processed_dir / doc_id / "v1" / "parsed.json").read_text(encoding="utf-8")
    )


def test_fallback_reparse_keeps_previous_docling_output(settings: Settings) -> None:
    doc = source("doc")
    add_doc(settings, doc, [FILLER, FILLER])
    parse_documents(settings, [doc], DOCLING_OK)
    gate_before = (settings.processed_dir / "doc" / "v1" / "gate.json").read_bytes()

    (report,) = parse_documents(settings, [doc], DOCLING_FALLS_BACK)

    assert report.outcome == "kept_previous_docling"
    assert "kept_previous_docling" in [i.code for i in report.gate.warnings]
    assert _parsed(settings, "doc")["parser"] == "docling"  # not overwritten
    assert (settings.processed_dir / "doc" / "v1" / "gate.json").read_bytes() == gate_before


def test_failed_reparse_keeps_previous_docling_output(settings: Settings) -> None:
    doc = source("doc")
    add_doc(settings, doc, [FILLER, FILLER])
    parse_documents(settings, [doc], DOCLING_OK)

    (report,) = parse_documents(settings, [doc], ALL_FAIL)

    assert report.outcome == "kept_previous_docling"
    assert _parsed(settings, "doc")["parser"] == "docling"
    assert not (settings.quarantine_dir / "doc").exists()


def test_fallback_without_previous_docling_is_written_normally(settings: Settings) -> None:
    doc = source("doc")
    add_doc(settings, doc, [FILLER, FILLER])

    (report,) = parse_documents(settings, [doc], DOCLING_FALLS_BACK)

    assert report.outcome == "passed_with_warnings"
    assert _parsed(settings, "doc")["parser"] == "pymupdf"


def test_previous_docling_of_a_different_file_is_not_kept(settings: Settings) -> None:
    doc = source("doc")
    add_doc(settings, doc, [FILLER, FILLER])
    parse_documents(settings, [doc], DOCLING_OK)
    add_doc(settings, doc, [FILLER, FILLER, FILLER])  # new file content, re-registered

    (report,) = parse_documents(settings, [doc], DOCLING_FALLS_BACK)

    assert report.outcome == "passed_with_warnings"
    parsed = _parsed(settings, "doc")
    assert parsed["parser"] == "pymupdf" and parsed["pdf_page_count"] == 3


def test_new_docling_parse_replaces_previous_docling_parse(settings: Settings) -> None:
    doc = source("doc")
    add_doc(settings, doc, [FILLER, FILLER])
    parse_documents(settings, [doc], DOCLING_OK)

    (report,) = parse_documents(settings, [doc], DOCLING_OK)

    assert report.outcome == "passed"
    assert _parsed(settings, "doc")["parser"] == "docling"
