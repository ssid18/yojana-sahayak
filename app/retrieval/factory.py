"""The retriever the settings ask for: dense (default) or hybrid, each optionally with the
cross-encoder reranker (`retrieval_rerank`)."""

from app.config import Settings
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever


def build_retriever(
    client,  # noqa: ANN001
    embedder,  # noqa: ANN001
    settings: Settings,
    indexed: list[str],
    reranker=None,  # noqa: ANN001 (app.retrieval.rerank.Reranker; loaded here if not given)
) -> DenseRetriever:
    if settings.retrieval_rerank and reranker is None:
        from app.retrieval.rerank import BGEReranker, Reranker

        reranker = Reranker(BGEReranker(settings), settings.reranker_max_length)
    cls = HybridRetriever if settings.retrieval_mode == "hybrid" else DenseRetriever
    return cls(
        client,
        embedder,
        settings,
        indexed,
        reranker=reranker if settings.retrieval_rerank else None,
    )
