"""Download approved source PDFs into data/raw/<scheme_id>/<doc_id>.pdf.

One attempt per document, TLS verification always on. Any failure raises
DownloadError with the URL and target path, so the file can be fetched manually and
registered with `python -m ingestion.run register-manual --doc <doc_id>`.

Each PDF gets a sidecar `<doc_id>.meta.json` recording how and when it was obtained.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from app.config import Settings
from ingestion.sources import SourceRecord

PDF_MAGIC = b"%PDF-"
USER_AGENT = "yojana-sahayak-ingest/0.1 (document research; one request per file)"


class DownloadError(Exception):
    def __init__(self, record: SourceRecord, target: Path, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"{record.doc_id}: {reason}. Download manually from {record.source_url} "
            f"and save it as {target}, then run: "
            f"python -m ingestion.run register-manual --doc {record.doc_id}"
        )


class DownloadMeta(BaseModel):
    doc_id: str
    source_url: str
    final_url: str
    method: Literal["http", "manual"]
    downloaded_at: datetime
    content_hash: str
    size_bytes: int
    content_type: str | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def meta_path(pdf_path: Path) -> Path:
    return pdf_path.with_suffix(".meta.json")


def load_meta(record: SourceRecord, raw_dir: Path) -> DownloadMeta | None:
    path = meta_path(record.raw_path(raw_dir))
    if not path.exists():
        return None
    return DownloadMeta.model_validate_json(path.read_text(encoding="utf-8"))


def _write_meta(pdf_path: Path, meta: DownloadMeta) -> None:
    meta_path(pdf_path).write_text(
        json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8"
    )


def make_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        verify=True,
        follow_redirects=True,
        timeout=settings.download_timeout_s,
        headers={"User-Agent": USER_AGENT},
    )


def _describe_http_error(exc: httpx.HTTPError) -> str:
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate" in text.lower():
        return f"TLS certificate verification failed ({type(exc).__name__})"
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return f"{type(exc).__name__}: {text or 'connection failed'}"


def download_source(
    record: SourceRecord, raw_dir: Path, client: httpx.Client, max_mb: int
) -> DownloadMeta:
    target = record.raw_path(raw_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    max_bytes = max_mb * 1024 * 1024

    try:
        with client.stream("GET", record.source_url) as response:
            response.raise_for_status()
            size = 0
            with tmp.open("wb") as f:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise DownloadError(record, target, f"file larger than {max_mb} MB")
                    f.write(chunk)
            final_url = str(response.url)
            content_type = response.headers.get("content-type")
    except httpx.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise DownloadError(record, target, _describe_http_error(exc)) from None
    except DownloadError:
        tmp.unlink(missing_ok=True)
        raise

    with tmp.open("rb") as f:
        head = f.read(len(PDF_MAGIC))
    if head != PDF_MAGIC:
        tmp.unlink(missing_ok=True)
        raise DownloadError(
            record, target, f"response is not a PDF (content-type: {content_type or 'unknown'})"
        )

    tmp.replace(target)
    meta = DownloadMeta(
        doc_id=record.doc_id,
        source_url=record.source_url,
        final_url=final_url,
        method="http",
        downloaded_at=datetime.now(UTC),
        content_hash=sha256_file(target),
        size_bytes=target.stat().st_size,
        content_type=content_type,
    )
    _write_meta(target, meta)
    return meta


def register_manual(record: SourceRecord, raw_dir: Path) -> DownloadMeta:
    """Record a PDF the owner downloaded by hand. downloaded_at = the file's mtime."""
    target = record.raw_path(raw_dir)
    if not target.exists():
        raise DownloadError(record, target, "file not found")
    with target.open("rb") as f:
        if f.read(len(PDF_MAGIC)) != PDF_MAGIC:
            raise DownloadError(record, target, "file is not a PDF")

    meta = DownloadMeta(
        doc_id=record.doc_id,
        source_url=record.source_url,
        final_url=record.source_url,
        method="manual",
        downloaded_at=datetime.fromtimestamp(target.stat().st_mtime, tz=UTC),
        content_hash=sha256_file(target),
        size_bytes=target.stat().st_size,
    )
    _write_meta(target, meta)
    return meta
