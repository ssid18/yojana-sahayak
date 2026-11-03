"""Embed reviewed chunks and write them to Qdrant (§7, D3, D4, D16).

Per document, in this order:
1. Rebuild the chunks and require them to equal the reviewed dry-run file
   (`chunks_c<chunker_version>.json`) exactly, and to pass validation.
2. Embed every chunk in memory (dense + sparse). If embedding fails, nothing is written.
3. Write the points with `is_current=false` (invisible to retrieval).
4. Check the point count for this doc/version/chunker_version.
5. Flip flags: this version current; every other version (and, with --rechunk, the
   previous chunker version's points of the same version) not current.
6. With --rechunk only: delete this version's points from older chunker versions.
7. Add the manifest row. A crash before this leaves a safe, repairable state.

A document whose manifest row already matches its file hash is skipped without loading
the model, unless --rechunk is given.
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.config import Settings
from app.embeddings.bge_m3 import DENSE_DIM, Embedder, TokenCounter
from app.vectorstore import (
    DENSE,
    SPARSE,
    ChunkPayload,
    doc_filter,
    point_id,
)
from ingestion.chunk import (
    CHUNKER_VERSION,
    Chunk,
    ChunkSettings,
    chunk_document,
    validate_chunks,
)
from ingestion.chunk_report import load_gated
from ingestion.download import load_meta
from ingestion.manifest import ManifestRow, append_row, current_row, load_manifest
from ingestion.sources import SourceRecord

UPSERT_BATCH = 64


class IndexingError(Exception):
    pass


class IndexOutcome(BaseModel):
    doc_id: str
    scheme_id: str
    version: int | None = None
    status: Literal["indexed", "unchanged", "failed"]
    chunks: int = 0
    points_written: int = 0
    demoted: int = 0  # points of other versions / chunker versions set is_current=false
    removed_old_chunker: int = 0
    manifest_row_added: bool = False
    max_input_tokens: int | None = None
    embed_s: float | None = None
    chunks_per_s: float | None = None
    note: str | None = None


def chunks_path(version_dir: Path) -> Path:
    return version_dir / f"chunks_c{CHUNKER_VERSION}.json"


def load_reviewed_chunks(
    version_dir: Path,
    fresh: list[Chunk],
) -> list[Chunk]:
    path = chunks_path(version_dir)
    if not path.exists():
        raise IndexingError(f"{path.name} not found: run the chunk dry run and review it first")
    reviewed = [Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
    if [c.model_dump() for c in reviewed] != [c.model_dump() for c in fresh]:
        raise IndexingError(
            f"{path.name} differs from what the chunker produces now; re-run chunk and review"
        )
    return fresh


def _count(client, collection: str, flt) -> int:  # noqa: ANN001
    return client.count(collection, count_filter=flt, exact=True).count


def _others_filter(doc_id: str, version: int):  # noqa: ANN202
    """Points of this document outside (version, CHUNKER_VERSION)."""
    from qdrant_client import models

    this = models.Filter(
        must=[
            models.FieldCondition(key="version", match=models.MatchValue(value=version)),
            models.FieldCondition(
                key="chunker_version", match=models.MatchValue(value=CHUNKER_VERSION)
            ),
        ]
    )
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))],
        must_not=[this],
    )


def index_document(
    settings: Settings,
    record: SourceRecord,
    client,  # noqa: ANN001
    get_embedder: Callable[[], Embedder],
    count: TokenCounter,
    cfg: ChunkSettings,
    rechunk: bool = False,
    now: datetime | None = None,
) -> IndexOutcome:
    from qdrant_client import models

    out = IndexOutcome(doc_id=record.doc_id, scheme_id=record.scheme_id, status="failed")
    coll = settings.qdrant_collection
    try:
        doc, gate, version_dir = load_gated(settings, record)
        version = out.version = gate.version
        chunks = load_reviewed_chunks(version_dir, chunk_document(doc, record, version, count, cfg))
        problems = validate_chunks(doc, record, chunks, count, cfg)
        if problems:
            raise IndexingError(f"chunk validation failed: {problems[:3]}")
    except Exception as exc:  # noqa: BLE001 (reported per document, run continues)
        out.note = str(exc)
        return out
    out.chunks = len(chunks)

    manifest = current_row(load_manifest(settings.manifest_csv), record.doc_id)
    current_now = _count(
        client,
        coll,
        doc_filter(record.doc_id, version, chunker_version=CHUNKER_VERSION, is_current=True),
    )
    if manifest and manifest.version == version and manifest.content_hash == gate.content_hash:
        if not rechunk:
            if current_now == len(chunks):
                out.status, out.note = "unchanged", "same file hash as the manifest; skipped"
            else:
                out.note = (
                    f"manifest has v{version} but Qdrant holds {current_now} current points "
                    f"for chunker_version {CHUNKER_VERSION} (expected {len(chunks)}); "
                    "re-run with --rechunk"
                )
            return out
    elif manifest and manifest.version > version:
        out.note = f"manifest is at v{manifest.version}, newer than parsed v{version}"
        return out

    texts = [c.embedding_text() for c in chunks]
    out.max_input_tokens = max(count(t) for t in texts)
    embedder = get_embedder()
    limit = getattr(embedder, "max_length", None)
    if limit is not None and out.max_input_tokens + 2 > limit:  # +2: BOS/EOS
        out.note = f"longest chunk ({out.max_input_tokens} tokens) would be truncated"
        return out

    started = time.perf_counter()
    try:
        embeddings = embedder.embed_documents(texts)
    except Exception as exc:  # noqa: BLE001 — nothing written yet
        out.note = f"embedding failed, nothing written: {exc}"
        return out
    out.embed_s = round(time.perf_counter() - started, 2)
    out.chunks_per_s = round(len(chunks) / out.embed_s, 2) if out.embed_s else None
    bad = [
        i
        for i, e in enumerate(embeddings)
        if len(e.dense) != DENSE_DIM or not e.sparse or len(embeddings) != len(chunks)
    ]
    if bad:
        out.note = f"embedding output malformed for {len(bad)} chunk(s); nothing written"
        return out

    indexed_at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    points = []
    for chunk, emb in zip(chunks, embeddings, strict=True):
        payload = ChunkPayload(
            **chunk.model_dump(),
            is_current=False,
            embedding_model=embedder.model_name,
            embedding_revision=embedder.revision,
            content_hash=gate.content_hash,
            indexed_at=indexed_at,
        )
        indices = sorted(emb.sparse)
        points.append(
            models.PointStruct(
                id=point_id(chunk.chunk_id),
                vector={
                    DENSE: emb.dense,
                    SPARSE: models.SparseVector(
                        indices=indices, values=[emb.sparse[i] for i in indices]
                    ),
                },
                payload=payload.model_dump(exclude_none=True),
            )
        )

    # 3. write, invisible to retrieval
    for i in range(0, len(points), UPSERT_BATCH):
        client.upsert(coll, points=points[i : i + UPSERT_BATCH], wait=True)
    out.points_written = len(points)

    # 4. verify the count before anything becomes visible
    this_version = doc_filter(record.doc_id, version, chunker_version=CHUNKER_VERSION)
    stored = _count(client, coll, this_version)
    if stored != len(chunks):
        out.note = f"count check failed: {stored} points stored, {len(chunks)} expected"
        return out

    # 5. flip flags: this version current, everything else of this document not current
    others = _others_filter(record.doc_id, version)
    out.demoted = _count(
        client,
        coll,
        models.Filter(
            must=[
                *others.must,
                models.FieldCondition(key="is_current", match=models.MatchValue(value=True)),
            ],
            must_not=others.must_not,
        ),
    )
    client.set_payload(coll, payload={"is_current": True}, points=this_version, wait=True)
    client.set_payload(coll, payload={"is_current": False}, points=others, wait=True)

    # 6. --rechunk: remove this version's points from older chunker versions
    if rechunk:
        old = models.Filter(
            must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=record.doc_id)),
                models.FieldCondition(key="version", match=models.MatchValue(value=version)),
            ],
            must_not=[
                models.FieldCondition(
                    key="chunker_version", match=models.MatchValue(value=CHUNKER_VERSION)
                )
            ],
        )
        out.removed_old_chunker = _count(client, coll, old)
        if out.removed_old_chunker:
            client.delete(coll, points_selector=models.FilterSelector(filter=old), wait=True)

    current_after = _count(client, coll, doc_filter(record.doc_id, is_current=True))
    if current_after != len(chunks):
        out.note = f"flag check failed: {current_after} current points, {len(chunks)} expected"
        return out

    # 7. manifest row last
    meta = load_meta(record, settings.raw_dir)
    out.manifest_row_added = append_row(
        settings.manifest_csv,
        ManifestRow(
            doc_id=record.doc_id,
            scheme_id=record.scheme_id,
            document_title=record.document_title,
            version=version,
            source_url=record.source_url,
            downloaded_at=meta.downloaded_at.isoformat() if meta else "",
            content_hash=gate.content_hash,
        ),
    )
    out.status = "indexed"
    return out


def index_meta(settings: Settings, embedder_model: str, embedder_revision: str) -> dict:
    return {
        "embedding_model": embedder_model,
        "embedding_revision": embedder_revision,
        "dense": {"name": DENSE, "size": DENSE_DIM, "distance": "cosine"},
        "sparse": {"name": SPARSE, "weights": "BGE-M3 lexical weights (token id -> weight)"},
        "collection": settings.qdrant_collection,
        "qdrant": settings.qdrant_url or "local:data/qdrant",
        "chunker_version": CHUNKER_VERSION,
    }


def write_index_meta(settings: Settings, meta: dict) -> bool:
    """Write data/index_meta.json only if it changed (keeps reruns byte-identical)."""
    path = settings.index_meta_path
    text = json.dumps(meta, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True
