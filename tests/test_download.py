from pathlib import Path

import httpx
import pytest

from ingestion.download import (
    DownloadError,
    download_source,
    load_meta,
    register_manual,
    sha256_file,
)
from ingestion.sources import SourceRecord

PDF_BYTES = b"%PDF-1.4\n% synthetic test bytes\n%%EOF\n"


def record() -> SourceRecord:
    return SourceRecord(
        doc_id="doc_a",
        scheme_id="pmay_u",
        document_title="Test Doc A",
        source_url="https://example.gov.in/a.pdf",
        doc_type="guideline",
        expect_tables=False,
        status="approved",
    )


def client_for(handler, calls: list[httpx.Request]) -> httpx.Client:
    def recording(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(recording), follow_redirects=True)


def test_successful_download_writes_pdf_and_metadata(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    client = client_for(
        lambda r: httpx.Response(
            200, content=PDF_BYTES, headers={"content-type": "application/pdf"}
        ),
        calls,
    )

    meta = download_source(record(), tmp_path, client, max_mb=5)

    pdf = tmp_path / "pmay_u" / "doc_a.pdf"
    assert pdf.read_bytes() == PDF_BYTES
    assert meta.content_hash == sha256_file(pdf)
    assert meta.method == "http" and meta.size_bytes == len(PDF_BYTES)
    assert load_meta(record(), tmp_path) == meta
    assert len(calls) == 1


def test_html_instead_of_pdf_is_rejected(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    client = client_for(
        lambda r: httpx.Response(
            200, text="<html>Integrated Portal</html>", headers={"content-type": "text/html"}
        ),
        calls,
    )

    with pytest.raises(DownloadError) as exc:
        download_source(record(), tmp_path, client, max_mb=5)

    message = str(exc.value)
    assert "not a PDF" in message and "text/html" in message
    assert "https://example.gov.in/a.pdf" in message and "register-manual --doc doc_a" in message
    assert not any((tmp_path / "pmay_u").iterdir())  # no partial or bogus file left behind


def test_tls_failure_is_reported_once_without_retry(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate"
        )

    with pytest.raises(DownloadError) as exc:
        download_source(record(), tmp_path, client_for(fail, calls), max_mb=5)

    assert exc.value.reason.startswith("TLS certificate verification failed")
    assert len(calls) == 1


def test_http_error_status(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="HTTP 404"):
        download_source(record(), tmp_path, client_for(lambda r: httpx.Response(404), []), max_mb=5)


def test_size_cap(tmp_path: Path) -> None:
    big = PDF_BYTES + b"x" * (1024 * 1024 + 1)
    with pytest.raises(DownloadError, match="larger than 1 MB"):
        download_source(
            record(), tmp_path, client_for(lambda r: httpx.Response(200, content=big), []), max_mb=1
        )
    assert not (tmp_path / "pmay_u" / "doc_a.part").exists()


def test_register_manual(tmp_path: Path) -> None:
    pdf = tmp_path / "pmay_u" / "doc_a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(PDF_BYTES)

    meta = register_manual(record(), tmp_path)

    assert meta.method == "manual" and meta.content_hash == sha256_file(pdf)
    assert load_meta(record(), tmp_path) == meta


def test_register_manual_rejects_non_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "pmay_u" / "doc_a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_text("<html></html>")
    with pytest.raises(DownloadError, match="not a PDF"):
        register_manual(record(), tmp_path)
