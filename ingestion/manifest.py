"""Read side of `data/manifest.csv` (one row per indexed doc_id + version, §7).

Rows are written by the indexer only after a version's chunks are stored and marked
current (D4). Parsing uses the manifest to work out the next version number and to
detect duplicate content across different doc_ids.
"""

import csv
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel


class ManifestRow(BaseModel):
    doc_id: str
    scheme_id: str
    document_title: str
    version: int
    source_url: str
    downloaded_at: str
    content_hash: str
    effective_from: str = ""
    effective_until: str = ""


COLUMNS = list(ManifestRow.model_fields)


def load_manifest(path: Path) -> list[ManifestRow]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [ManifestRow(**row) for row in csv.DictReader(f)]


def append_row(path: Path, row: ManifestRow) -> bool:
    """Add a (doc_id, version) row; False if it is already there. Written atomically."""
    rows = load_manifest(path)
    if any(r.doc_id == row.doc_id and r.version == row.version for r in rows):
        return False
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(r.model_dump() for r in sorted(rows, key=lambda r: (r.doc_id, r.version)))
    tmp.replace(path)
    return True


def current_row(rows: Iterable[ManifestRow], doc_id: str) -> ManifestRow | None:
    versions = [r for r in rows if r.doc_id == doc_id]
    return max(versions, key=lambda r: r.version) if versions else None


def planned_version(rows: list[ManifestRow], doc_id: str, content_hash: str) -> tuple[int, bool]:
    """Return (version, unchanged). Unchanged means the hash matches the current version."""
    current = current_row(rows, doc_id)
    if current is None:
        return 1, False
    if current.content_hash == content_hash:
        return current.version, True
    return current.version + 1, False


def hash_owners(rows: Iterable[ManifestRow]) -> dict[str, set[str]]:
    owners: dict[str, set[str]] = {}
    for row in rows:
        owners.setdefault(row.content_hash, set()).add(row.doc_id)
    return owners
