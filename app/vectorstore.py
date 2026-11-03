"""Qdrant access shared by indexing and (step 4) retrieval.

- Local embedded mode (`data/qdrant/`) unless `QDRANT_URL` is set (D10). Local storage
  is locked by qdrant-client's own lock file (`data/qdrant/.lock`), so a second process
  fails immediately with `StorageLockedError` instead of corrupting the store.
- One collection with named vectors: `dense` (1024, cosine) and `sparse` (BGE-M3
  lexical weights). An existing collection with a different layout is an error, never
  silently recreated.
- `ChunkPayload` is the payload schema (§7); payloads are validated on write and read.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel

from app.config import Settings
from app.embeddings.bge_m3 import DENSE_DIM

DENSE, SPARSE = "dense", "sparse"
# Fixed namespace: point id = uuid5(namespace, chunk_id) (D3). Never change it.
POINT_NAMESPACE = uuid.UUID("6f1d4c1e-3b0a-5e7f-9a51-7c2d8e4b9f10")


class StorageLockedError(RuntimeError):
    pass


class CollectionMismatchError(RuntimeError):
    pass


class ChunkPayload(BaseModel):
    chunk_id: str
    doc_id: str
    scheme_id: str
    document_title: str
    doc_type: str
    source_url: str
    version: int
    chunker_version: int
    chunk_index: int
    page_start: int
    page_end: int
    section: str
    content_type: Literal["text", "table"]
    context_header: str
    text: str
    token_count: int
    table_part: str | None = None
    oversized_row: bool = False
    merged_sections: int = 1
    overflow_reason: str | None = None
    folded_parent: str | None = None
    is_current: bool
    embedding_model: str
    embedding_revision: str
    content_hash: str
    indexed_at: str


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


@contextmanager
def open_client(settings: Settings) -> Iterator["QdrantClient"]:  # noqa: F821
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        client = QdrantClient(url=settings.qdrant_url, api_key=key)
    else:
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        try:
            client = QdrantClient(path=str(settings.qdrant_path))
        except RuntimeError as exc:
            if "already accessed" in str(exc):
                raise StorageLockedError(
                    f"{settings.qdrant_path} is open in another process; "
                    "run ingestion and the CLI one at a time"
                ) from None
            raise
    try:
        yield client
    finally:
        client.close()


def ensure_collection(client, settings: Settings) -> None:  # noqa: ANN001
    """Create the collection if missing; refuse one with a different vector layout."""
    from qdrant_client import models

    name = settings.qdrant_collection
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={
                DENSE: models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )
        if settings.qdrant_url:  # payload indexes only matter on a server
            for field, schema in (
                ("scheme_id", models.PayloadSchemaType.KEYWORD),
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("version", models.PayloadSchemaType.INTEGER),
                ("is_current", models.PayloadSchemaType.BOOL),
            ):
                client.create_payload_index(name, field, field_schema=schema)
        return

    params = client.get_collection(name).config.params
    dense = (params.vectors or {}).get(DENSE) if isinstance(params.vectors, dict) else None
    sparse = params.sparse_vectors or {}
    if (
        dense is None
        or dense.size != DENSE_DIM
        or dense.distance != models.Distance.COSINE
        or SPARSE not in sparse
    ):
        raise CollectionMismatchError(
            f"collection {name!r} exists with a different vector layout; not touching it"
        )


def doc_filter(doc_id: str, version: int | None = None, **extra):  # noqa: ANN201
    from qdrant_client import models

    must = [models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    if version is not None:
        must.append(models.FieldCondition(key="version", match=models.MatchValue(value=version)))
    for key, value in extra.items():
        must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    return models.Filter(must=must)


def scroll_all(client, collection: str, flt=None, with_vectors: bool = False) -> list:  # noqa: ANN001
    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection,
            scroll_filter=flt,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=with_vectors,
        )
        points.extend(batch)
        if offset is None:
            return points
