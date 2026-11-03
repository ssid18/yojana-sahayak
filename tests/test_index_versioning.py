"""Indexing order (D4), versioning, idempotency and verify — fake embedder, temp Qdrant.

No model is loaded and nothing is downloaded: `FakeEmbedder` makes deterministic
vectors from the text, and Qdrant runs in local mode in a temp directory.
"""

import hashlib
import json
import math
import random

import pytest
from qdrant_client import QdrantClient, models

import ingestion.chunk
import ingestion.chunk_report
import ingestion.embed_index
import ingestion.run
import ingestion.verify_index
from app.config import Settings
from app.embeddings.bge_m3 import DENSE_DIM, Embedding
from app.vectorstore import (
    CollectionMismatchError,
    StorageLockedError,
    ensure_collection,
    open_client,
    point_id,
    scroll_all,
)
from ingestion.download import register_manual
from ingestion.manifest import load_manifest
from ingestion.parse import parse_with_pymupdf
from ingestion.run import cmd_chunk, cmd_index, cmd_verify, parse_documents
from tests.helpers import FILLER, make_pdf
from tests.test_chunk import SOURCE, _setup, words


class FakeEmbedder:
    def __init__(self, settings: Settings, fail: bool = False) -> None:
        self.model_name = settings.embedding_model
        self.revision = settings.embedding_revision
        self.fail = fail
        self.calls = 0

    def _one(self, text: str) -> Embedding:
        rng = random.Random(hashlib.sha256(text.encode()).hexdigest())
        dense = [rng.uniform(-1, 1) for _ in range(DENSE_DIM)]
        norm = math.sqrt(sum(x * x for x in dense))
        sparse = {int(hashlib.md5(w.encode()).hexdigest(), 16) % 50000: 0.5 for w in text.split()}
        return Embedding(dense=[x / norm for x in dense], sparse=sparse)

    def embed_documents(self, texts):  # noqa: ANN001, ANN201
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated embedding failure")
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> Embedding:
        return self._one(text)


def index(settings: Settings, **kwargs) -> int:
    embedder = kwargs.pop("embedder", None) or FakeEmbedder(settings)
    return cmd_index(settings, None, embedder_factory=lambda: embedder, count=words, **kwargs)


def points(settings: Settings) -> list:
    with open_client(settings) as client:
        return scroll_all(client, settings.qdrant_collection)


def chunks_file(settings: Settings, version: int = 1, cv: int = 1):  # noqa: ANN201
    return settings.processed_dir / "doc_a" / f"v{version}" / f"chunks_c{cv}.json"


@pytest.fixture
def ready(settings: Settings) -> Settings:
    """One approved, parsed, gate-passed and dry-run-chunked document."""
    _setup(settings)
    assert cmd_chunk(settings, None, count=words) == 0
    return settings


def test_index_writes_current_points_then_manifest_and_meta(ready: Settings) -> None:
    assert index(ready) == 0

    expected = json.loads(chunks_file(ready).read_text(encoding="utf-8"))
    stored = points(ready)
    assert len(stored) == len(expected) > 0
    assert all(p.payload["is_current"] for p in stored)
    assert {str(p.id) for p in stored} == {point_id(c["chunk_id"]) for c in expected}
    assert {p.payload["scheme_id"] for p in stored} == {"pmay_u"}
    (row,) = load_manifest(ready.manifest_csv)
    assert (row.doc_id, row.version) == ("doc_a", 1)
    meta = json.loads(ready.index_meta_path.read_text(encoding="utf-8"))
    assert meta["embedding_revision"] == ready.embedding_revision
    assert cmd_verify(ready, None, count=words) == 0


def test_reindexing_an_unchanged_document_changes_nothing(ready: Settings) -> None:
    index(ready)
    before = (
        ready.manifest_csv.read_bytes(),
        ready.index_meta_path.read_bytes(),
        sorted((str(p.id), json.dumps(p.payload, sort_keys=True)) for p in points(ready)),
    )
    second = FakeEmbedder(ready)

    assert index(ready, embedder=second) == 0

    assert second.calls == 0  # skipped before embedding
    after = (
        ready.manifest_csv.read_bytes(),
        ready.index_meta_path.read_bytes(),
        sorted((str(p.id), json.dumps(p.payload, sort_keys=True)) for p in points(ready)),
    )
    assert after == before
    (report,) = sorted(ready.reports_dir.glob("index_*.json"))[-1:]
    assert json.loads(report.read_text(encoding="utf-8"))["docs"][0]["status"] == "unchanged"


def test_changed_document_becomes_v2_and_v1_is_kept_non_current(ready: Settings) -> None:
    index(ready)
    record = SOURCE.model_copy(update={"expect_tables": False})
    make_pdf(record.raw_path(ready.raw_dir), [FILLER, FILLER, FILLER])  # new content
    register_manual(record, ready.raw_dir)
    parse_documents(ready, [record], (("pymupdf", parse_with_pymupdf),))
    assert cmd_chunk(ready, None, count=words) == 0

    assert index(ready) == 0

    stored = points(ready)
    v1 = [p for p in stored if p.payload["version"] == 1]
    v2 = [p for p in stored if p.payload["version"] == 2]
    assert v1 and v2  # old version never deleted
    assert not any(p.payload["is_current"] for p in v1)
    assert all(p.payload["is_current"] for p in v2)
    assert [r.version for r in load_manifest(ready.manifest_csv)] == [1, 2]
    assert cmd_verify(ready, None, count=words) == 0


def test_embedding_failure_writes_nothing(ready: Settings) -> None:
    assert index(ready, embedder=FakeEmbedder(ready, fail=True)) == 1
    assert points(ready) == []
    assert not ready.manifest_csv.exists()


def test_crash_before_flag_flip_leaves_points_hidden_and_rerun_repairs(
    ready: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("simulated crash")

    with monkeypatch.context() as m:
        m.setattr(QdrantClient, "set_payload", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            index(ready)

    stored = points(ready)
    assert stored and not any(p.payload["is_current"] for p in stored)  # invisible
    assert not ready.manifest_csv.exists()

    assert index(ready) == 0  # same ids overwritten, then flipped
    assert len(points(ready)) == len(stored)
    assert cmd_verify(ready, None, count=words) == 0


def test_index_refuses_chunks_that_differ_from_the_reviewed_dry_run(ready: Settings) -> None:
    path = chunks_file(ready)
    data = json.loads(path.read_text(encoding="utf-8"))
    data[0]["text"] += " edited"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert index(ready) == 1
    assert points(ready) == []


def test_index_refuses_without_a_dry_run(ready: Settings) -> None:
    chunks_file(ready).unlink()
    assert index(ready) == 1
    assert points(ready) == []


def test_new_chunker_version_needs_rechunk_which_replaces_only_that_version(
    ready: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    index(ready)
    old_ids = {str(p.id) for p in points(ready)}
    for module in (
        ingestion.chunk,
        ingestion.chunk_report,
        ingestion.embed_index,
        ingestion.verify_index,
        ingestion.run,
    ):
        monkeypatch.setattr(module, "CHUNKER_VERSION", 2)
    assert cmd_chunk(ready, None, count=words) == 0

    assert index(ready) == 1  # refused: same file, different chunker version
    assert {str(p.id) for p in points(ready)} == old_ids

    assert index(ready, rechunk=True) == 0
    stored = points(ready)
    assert {p.payload["chunker_version"] for p in stored} == {2}  # old points removed
    assert not ({str(p.id) for p in stored} & old_ids)
    assert len(load_manifest(ready.manifest_csv)) == 1  # same document version
    assert cmd_verify(ready, None, count=words) == 0


def test_verify_detects_flag_and_count_problems(ready: Settings) -> None:
    index(ready)
    first = points(ready)[0]
    with open_client(ready) as client:
        client.set_payload(ready.qdrant_collection, {"is_current": False}, points=[first.id])
    assert cmd_verify(ready, None, count=words) == 1

    with open_client(ready) as client:
        client.set_payload(ready.qdrant_collection, {"is_current": True}, points=[first.id])
    assert cmd_verify(ready, None, count=words) == 0
    with open_client(ready) as client:
        client.delete(ready.qdrant_collection, points_selector=[first.id])
    assert cmd_verify(ready, None, count=words) == 1


# ---------------------------------------------------------------- vector store


def test_local_storage_cannot_be_opened_twice(settings: Settings) -> None:
    with open_client(settings), pytest.raises(StorageLockedError), open_client(settings):
        pass


def test_existing_collection_with_another_layout_is_refused(settings: Settings) -> None:
    with open_client(settings) as client:
        client.create_collection(
            settings.qdrant_collection,
            vectors_config={"dense": models.VectorParams(size=8, distance=models.Distance.DOT)},
        )
        with pytest.raises(CollectionMismatchError):
            ensure_collection(client, settings)


def test_collection_layout_and_point_ids(settings: Settings) -> None:
    with open_client(settings) as client:
        ensure_collection(client, settings)
        params = client.get_collection(settings.qdrant_collection).config.params
        assert params.vectors["dense"].size == 1024
        assert params.vectors["dense"].distance == models.Distance.COSINE
        assert "sparse" in params.sparse_vectors
    assert point_id("abc") == point_id("abc") != point_id("abd")
