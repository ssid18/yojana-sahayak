"""Read-only checks of the Qdrant index against the reviewed chunks and the manifest.

Per approved document:
- the manifest's current version equals the gate-passed parsed version and file hash;
- current points == the reviewed chunks for that version (same chunk_ids, same text,
  point id = uuid5(chunk_id)), and no other point of the document is current;
- every payload validates against `ChunkPayload`, has the document's single scheme_id
  (matching sources.csv), the configured embedding model + revision and the file hash;
- the chunks rebuilt from payloads pass `validate_chunks` (all text present, whole
  table rows, split pieces repeat the header, budgets respected);
- dense vectors have 1024 dims and unit norm; sparse vectors are non-empty and positive.
Globally: the collection layout, no points from unknown documents, index_meta.json.
"""

import json
import math

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.embeddings.bge_m3 import DENSE_DIM, TokenCounter
from app.vectorstore import (
    DENSE,
    SPARSE,
    ChunkPayload,
    CollectionMismatchError,
    ensure_collection,
    point_id,
    scroll_all,
)
from ingestion.chunk import CHUNKER_VERSION, Chunk, ChunkSettings, validate_chunks
from ingestion.chunk_report import load_gated
from ingestion.embed_index import chunks_path, index_meta
from ingestion.manifest import current_row, load_manifest
from ingestion.sources import SourceRecord


class DocVerify(BaseModel):
    doc_id: str
    scheme_id: str
    manifest_version: int | None = None
    expected_chunks: int = 0
    points_total: int = 0
    points_current: int = 0
    problems: list[str] = []


class VerifyResult(BaseModel):
    collection_points: int = 0
    docs: list[DocVerify] = []
    problems: list[str] = []  # global

    @property
    def ok(self) -> bool:
        return not self.problems and not any(d.problems for d in self.docs)


def _verify_doc(
    settings: Settings,
    record: SourceRecord,
    points: list,
    count: TokenCounter,
    cfg: ChunkSettings,
) -> DocVerify:
    res = DocVerify(doc_id=record.doc_id, scheme_id=record.scheme_id, points_total=len(points))
    p = res.problems
    try:
        doc, gate, version_dir = load_gated(settings, record)
    except Exception as exc:  # noqa: BLE001
        p.append(f"no gate-passed parse: {exc}")
        return res
    row = current_row(load_manifest(settings.manifest_csv), record.doc_id)
    if row is None:
        p.append("no manifest row")
        return res
    res.manifest_version = row.version
    if row.version != gate.version or row.content_hash != gate.content_hash:
        p.append(f"manifest v{row.version} does not match parsed v{gate.version} / file hash")

    reviewed = [
        Chunk(**d) for d in json.loads(chunks_path(version_dir).read_text(encoding="utf-8"))
    ]
    res.expected_chunks = len(reviewed)

    payloads: list[tuple[object, ChunkPayload]] = []
    for pt in points:
        try:
            payloads.append((pt, ChunkPayload(**pt.payload)))
        except ValidationError as exc:
            p.append(f"point {pt.id}: invalid payload ({exc.error_count()} errors)")
    current = [(pt, pl) for pt, pl in payloads if pl.is_current]
    res.points_current = len(current)

    if {pl.scheme_id for _, pl in payloads} != {record.scheme_id}:
        p.append(f"scheme_ids {sorted({pl.scheme_id for _, pl in payloads})} != {record.scheme_id}")
    wrong_version = [
        pl.chunk_id
        for _, pl in current
        if pl.version != row.version or pl.chunker_version != CHUNKER_VERSION
    ]
    if wrong_version:
        p.append(
            f"{len(wrong_version)} current point(s) not from v{row.version}/c{CHUNKER_VERSION}"
        )
    for pt, pl in payloads:
        if str(pt.id) != point_id(pl.chunk_id):
            p.append(f"{pl.chunk_id}: point id is not uuid5(chunk_id)")
        if (pl.embedding_model, pl.embedding_revision) != (
            settings.embedding_model,
            settings.embedding_revision,
        ):
            p.append(f"{pl.chunk_id}: embedded with {pl.embedding_model}@{pl.embedding_revision}")
        if pl.is_current and pl.content_hash != row.content_hash:
            p.append(f"{pl.chunk_id}: content_hash differs from the manifest")

    by_index = sorted((pl for _, pl in current), key=lambda pl: pl.chunk_index)
    stored = [Chunk(**pl.model_dump(include=set(Chunk.model_fields))) for pl in by_index]
    if [c.model_dump() for c in stored] != [c.model_dump() for c in reviewed]:
        p.append(
            f"current points ({len(stored)}) differ from the reviewed chunks ({len(reviewed)})"
        )
    p.extend(f"validation: {msg}" for msg in validate_chunks(doc, record, stored, count, cfg))

    for pt, pl in current:
        dense = pt.vector.get(DENSE) if isinstance(pt.vector, dict) else None
        sparse = pt.vector.get(SPARSE) if isinstance(pt.vector, dict) else None
        if dense is None or len(dense) != DENSE_DIM:
            p.append(f"{pl.chunk_id}: dense vector missing or wrong size")
        elif abs(math.sqrt(sum(x * x for x in dense)) - 1.0) > 1e-3:
            p.append(f"{pl.chunk_id}: dense vector not normalised")
        if (
            sparse is None
            or not sparse.indices
            or len(sparse.indices) != len(sparse.values)
            or min(sparse.values) <= 0
        ):
            p.append(f"{pl.chunk_id}: sparse vector missing, empty or non-positive")
    return res


def verify_index(
    settings: Settings,
    client,  # noqa: ANN001
    records: list[SourceRecord],
    count: TokenCounter,
    cfg: ChunkSettings,
) -> VerifyResult:
    result = VerifyResult()
    coll = settings.qdrant_collection
    if not client.collection_exists(coll):
        result.problems.append(f"collection {coll!r} does not exist")
        return result
    try:
        ensure_collection(client, settings)
    except CollectionMismatchError as exc:
        result.problems.append(str(exc))
    result.collection_points = client.count(coll, exact=True).count

    points = scroll_all(client, coll, with_vectors=True)
    by_doc: dict[str, list] = {}
    for pt in points:
        by_doc.setdefault(pt.payload.get("doc_id", "?"), []).append(pt)
    known = {r.doc_id for r in records}
    strays = {d: len(v) for d, v in by_doc.items() if d not in known}
    if strays:
        result.problems.append(f"points from documents not approved: {strays}")
    for record in records:
        result.docs.append(_verify_doc(settings, record, by_doc.get(record.doc_id, []), count, cfg))

    path = settings.index_meta_path
    if not path.exists():
        result.problems.append("data/index_meta.json missing")
    elif json.loads(path.read_text(encoding="utf-8")) != index_meta(
        settings, settings.embedding_model, settings.embedding_revision
    ):
        result.problems.append("data/index_meta.json does not match the configuration")
    return result
