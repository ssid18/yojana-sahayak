"""Hybrid retrieval: BGE-M3 dense and sparse (lexical) search, merged per scheme with
Reciprocal Rank Fusion (RRF).

For each scheme queried, the dense and the sparse search each return the scheme's top
`max(size, retrieval_candidates_k)` current chunks. RRF scores every chunk by
sum(1 / (retrieval_rrf_k + rank)) over the searches that returned it (ranks from 1), so a
chunk ranked high by either search rises. The fused list is then cut to the size asked
for and goes through the same per-scheme merge as dense retrieval. RRF scores depend only
on ranks, so they are comparable across schemes.

The sparse query is the question's BGE-M3 lexical weights (token id -> weight), computed
in the same forward pass as its dense vector; Qdrant scores it by dot product against the
stored chunk weights.
"""

from collections.abc import Sequence

from app.retrieval.dense import DenseRetriever, RetrievedChunk, _order
from app.vectorstore import SPARSE


def rrf_fuse(rankings: Sequence[Sequence[RetrievedChunk]], k: int) -> list[RetrievedChunk]:
    """Fuse ranked lists: score = sum of 1 / (k + rank). Ties keep the dense order rule
    (scheme, document, chunk index), so the result is deterministic."""
    scores: dict[str, float] = {}
    first: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(chunk.chunk_id, chunk)
    return _order([first[c].model_copy(update={"score": s}) for c, s in scores.items()])


def sparse_query(weights: dict[int, float]):  # noqa: ANN201 (qdrant models.SparseVector)
    """The query's lexical weights in the shape the chunks were indexed with."""
    from qdrant_client import models

    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[weights[i] for i in indices])


class HybridRetriever(DenseRetriever):
    def _sparse(self, weights: dict[int, float], scheme_id: str, limit: int) -> list:
        if not weights:  # a question with no lexical weight has nothing to match
            return []
        return self._search(sparse_query(weights), SPARSE, scheme_id, limit)

    def _pool(self, embedding, scheme_id: str, size: int) -> list[RetrievedChunk]:  # noqa: ANN001
        depth = max(size, self.settings.retrieval_candidates_k)
        dense = self._query(embedding.dense, scheme_id, depth)
        sparse = self._sparse(embedding.sparse, scheme_id, depth)
        return rrf_fuse([dense, sparse], self.settings.retrieval_rrf_k)[:size]
