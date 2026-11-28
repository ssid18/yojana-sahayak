"""Dense retrieval (the baseline) and the shared retrieval flow. Every query filters
`is_current=true`.

Scope (priority order):
1. `--scheme <id>`: that scheme only (must be indexed).
2. Scheme names in the question (`detect_schemes`): one indexed scheme -> that scheme;
   several -> per-scheme retrieval limited to them. Named schemes with nothing indexed
   (e.g. pm_jay) are reported in `not_indexed`.
3. Nothing named: per-scheme retrieval over every indexed scheme.

Per-scheme retrieval: top `per_scheme_k` per scheme_id, then `merge_per_scheme`: each
scheme's best `min_per_scheme` chunks are always kept, remaining slots up to `top_k`
are filled by global score. Cosine scores from one model/collection are comparable.

Each scheme's candidates come from `_pool` (here: the dense search; hybrid.py adds the
sparse search and fusion). With a reranker, `retrieval_candidates_k` candidates per scheme
are reranked first and the merge uses the reranker's scores, which are comparable across
schemes for one question.

Indexed schemes = scheme_ids with a current row in data/manifest.csv.
"""

import time
from typing import Literal

from pydantic import BaseModel

from app.config import Settings
from app.retrieval.schemes import detect_schemes
from app.vectorstore import DENSE, ChunkPayload


class RetrievedChunk(BaseModel):
    payload: ChunkPayload
    score: float
    guaranteed: bool = False  # kept by the min-per-scheme rule

    @property
    def chunk_id(self) -> str:
        return self.payload.chunk_id

    @property
    def scheme_id(self) -> str:
        return self.payload.scheme_id


class Scope(BaseModel):
    mode: Literal["explicit", "detected", "unscoped"]
    schemes: list[str]  # schemes that will be queried
    detected: list[str] = []  # every scheme named in the question
    not_indexed: list[str] = []  # named but nothing indexed (e.g. pm_jay)
    per_scheme: bool  # True: per-scheme retrieval + merge; False: one filtered query
    warning: str | None = None


class RerankInfo(BaseModel):
    candidates: int = 0  # candidates scored by the reranker, over every queried scheme
    truncated: list[str] = []  # chunk ids whose question + passage exceeded the max length


class Retrieval(BaseModel):
    scope: Scope
    chunks: list[RetrievedChunk]  # final set, score descending
    queried: list[str]  # scheme_ids actually queried
    hits_per_scheme: dict[str, int]  # candidates returned per scheme before merging
    notes: list[str] = []
    duration_ms: float = 0.0
    rerank: RerankInfo | None = None  # only when a reranker is used


class ScopeError(ValueError):
    pass


def resolve_scope(question: str, scheme: str | None, indexed: list[str]) -> Scope:
    detected = detect_schemes(question)
    if scheme is not None:
        if scheme not in indexed:
            raise ScopeError(f"--scheme {scheme}: not indexed (indexed: {', '.join(indexed)})")
        others = [s for s in detected if s != scheme]
        warning = (
            f"--scheme {scheme} overrides scheme name(s) in the question: {', '.join(others)}"
            if others
            else None
        )
        return Scope(
            mode="explicit",
            schemes=[scheme],
            detected=detected,
            per_scheme=False,
            warning=warning,
        )
    named = [s for s in detected if s in indexed]
    missing = [s for s in detected if s not in indexed]
    if named:
        return Scope(
            mode="detected",
            schemes=named,
            detected=detected,
            not_indexed=missing,
            per_scheme=len(named) > 1,
        )
    if missing:  # only not-indexed schemes named: nothing to search
        return Scope(
            mode="detected", schemes=[], detected=detected, not_indexed=missing, per_scheme=False
        )
    return Scope(mode="unscoped", schemes=list(indexed), per_scheme=True)


def _order(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return sorted(
        chunks,
        key=lambda c: (-c.score, c.payload.scheme_id, c.payload.doc_id, c.payload.chunk_index),
    )


def merge_per_scheme(
    results: dict[str, list[RetrievedChunk]], top_k: int, min_per_scheme: int
) -> tuple[list[RetrievedChunk], list[str]]:
    """Guaranteed best `min_per_scheme` per scheme, then fill to `top_k` by score."""
    notes: list[str] = []
    seen: set[str] = set()
    final: list[RetrievedChunk] = []
    for scheme_id in sorted(results):
        ranked = _order(results[scheme_id])
        if not ranked:
            notes.append(f"{scheme_id}: queried, no current chunks returned")
        elif len(ranked) < min_per_scheme:
            notes.append(f"{scheme_id}: only {len(ranked)} chunk(s), below min_per_scheme")
        for c in ranked[:min_per_scheme]:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                final.append(c.model_copy(update={"guaranteed": True}))
    if len(final) > top_k:
        notes.append(f"min_per_scheme x schemes ({len(final)}) exceeds top_k ({top_k})")
    pool = _order([c for chunks in results.values() for c in chunks])
    for c in pool:
        if len(final) >= top_k:
            break
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        final.append(c)
    duplicates = sum(len(v) for v in results.values()) - len(
        {c.chunk_id for v in results.values() for c in v}
    )
    if duplicates:
        notes.append(f"{duplicates} duplicate chunk(s) across scheme results removed")
    return _order(final), notes


class DenseRetriever:
    def __init__(
        self,
        client,  # noqa: ANN001
        embedder,  # noqa: ANN001
        settings: Settings,
        indexed: list[str],
        reranker=None,  # noqa: ANN001 (app.retrieval.rerank.Reranker)
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.settings = settings
        self.indexed = sorted(indexed)
        self.reranker = reranker

    def _filter(self, scheme_id: str):  # noqa: ANN202 (qdrant models.Filter, lazy import)
        from qdrant_client import models

        return models.Filter(
            must=[
                models.FieldCondition(key="is_current", match=models.MatchValue(value=True)),
                models.FieldCondition(key="scheme_id", match=models.MatchValue(value=scheme_id)),
            ]
        )

    def _search(self, query, using: str, scheme_id: str, limit: int) -> list[RetrievedChunk]:  # noqa: ANN001
        hits = self.client.query_points(
            self.settings.qdrant_collection,
            query=query,
            using=using,
            query_filter=self._filter(scheme_id),
            limit=limit,
            with_payload=True,
        ).points
        return [RetrievedChunk(payload=ChunkPayload(**h.payload), score=h.score) for h in hits]

    def _query(self, vector: list[float], scheme_id: str, limit: int) -> list[RetrievedChunk]:
        return self._search(vector, DENSE, scheme_id, limit)

    def _pool(self, embedding, scheme_id: str, size: int) -> list[RetrievedChunk]:  # noqa: ANN001
        """A scheme's best `size` candidates, best first."""
        return self._query(embedding.dense, scheme_id, size)

    def _candidates(
        self,
        question: str,
        embedding,  # noqa: ANN001
        scheme_id: str,
        limit: int,
        info: RerankInfo | None,
    ) -> list[RetrievedChunk]:
        if self.reranker is None:
            return self._pool(embedding, scheme_id, limit)
        pool = self._pool(embedding, scheme_id, max(limit, self.settings.retrieval_candidates_k))
        ranked, truncated = self.reranker.rerank(question, pool)
        info.candidates += len(pool)
        info.truncated = sorted({*info.truncated, *truncated})
        return ranked[:limit]

    def retrieve(
        self, question: str, scheme: str | None = None, top_k: int | None = None
    ) -> Retrieval:
        started = time.perf_counter()
        s = self.settings
        top_k = top_k or s.retrieval_top_k
        scope = resolve_scope(question, scheme, self.indexed)
        if not scope.schemes:
            return Retrieval(scope=scope, chunks=[], queried=[], hits_per_scheme={})
        embedding = self.embedder.embed_query(question)
        info = RerankInfo() if self.reranker is not None else None
        results: dict[str, list[RetrievedChunk]] = {}
        limit = s.retrieval_per_scheme_k if scope.per_scheme else top_k
        for scheme_id in scope.schemes:
            results[scheme_id] = self._candidates(question, embedding, scheme_id, limit, info)
        if scope.per_scheme:
            chunks, notes = merge_per_scheme(results, top_k, s.retrieval_min_per_scheme)
        else:
            chunks, notes = _order(next(iter(results.values()))), []
        return Retrieval(
            scope=scope,
            chunks=chunks,
            queried=list(results),
            hits_per_scheme={k: len(v) for k, v in results.items()},
            notes=notes,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
            rerank=info,
        )
