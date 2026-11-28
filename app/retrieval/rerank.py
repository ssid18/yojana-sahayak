"""Cross-encoder reranking with bge-reranker-v2-m3 (multilingual), through FlagEmbedding's
FlagReranker, CPU / fp32.

The reranker reads the question together with each candidate passage, the same text that
was embedded (context header, blank line, chunk body), and returns a relevance score
(a raw logit: higher is more relevant, compared only within one question). A pair longer
than `reranker_max_length` tokens is truncated by the model (the passage's end first);
those chunks are reported. Scores for the current question are cached, so the passage
set given to the LLM and the longer metrics list share one scoring pass.

Weights are downloaded once, at the pinned revision, from an explicit file list.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from app.config import Settings
from app.retrieval.dense import RetrievedChunk, _order

# Everything FlagReranker loads from a local folder; nothing else.
RERANKER_FILES = (
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def fetch_reranker_weights(settings: Settings) -> Path:
    """Local snapshot folder of the pinned revision (downloads missing files only)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            settings.reranker_model,
            revision=settings.reranker_revision,
            allow_patterns=list(RERANKER_FILES),
        )
    )


def passage_text(chunk: RetrievedChunk) -> str:
    return f"{chunk.payload.context_header}\n\n{chunk.payload.text}"


class PairScorer(Protocol):
    def score(self, question: str, passages: Sequence[str]) -> list[float]: ...

    def pair_tokens(self, question: str, passage: str) -> int: ...


class BGEReranker:
    """bge-reranker-v2-m3 via FlagEmbedding, on the embedding device."""

    def __init__(self, settings: Settings) -> None:
        from FlagEmbedding import FlagReranker

        self.model_name = settings.reranker_model
        self.revision = settings.reranker_revision
        self.max_length = settings.reranker_max_length
        self._model = FlagReranker(
            str(fetch_reranker_weights(settings)),
            use_fp16=False,
            devices=settings.embedding_device,
            batch_size=settings.reranker_batch_size,
            max_length=self.max_length,
        )
        self._tokenizer = self._model.tokenizer
        self._special = self._tokenizer.num_special_tokens_to_add(pair=True)

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        scores = self._model.compute_score([(question, p) for p in passages])
        return [float(s) for s in (scores if isinstance(scores, list) else [scores])]

    def pair_tokens(self, question: str, passage: str) -> int:
        def length(text: str) -> int:
            return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

        return length(question) + length(passage) + self._special


class Reranker:
    """Reranks a scheme's candidates; caches scores for the current question."""

    def __init__(self, scorer: PairScorer, max_length: int) -> None:
        self.scorer = scorer
        self.max_length = max_length
        self.scored = 0  # pairs actually sent to the model (cache misses)
        self._question: str | None = None
        self._cache: dict[str, tuple[float, bool]] = {}

    def rerank(
        self, question: str, chunks: Sequence[RetrievedChunk]
    ) -> tuple[list[RetrievedChunk], list[str]]:
        """The chunks with the reranker's scores, best first, and the ids of chunks whose
        pair was truncated."""
        if question != self._question:
            self._question, self._cache = question, {}
        new = [c for c in chunks if c.chunk_id not in self._cache]
        if new:
            texts = [passage_text(c) for c in new]
            scores = self.scorer.score(question, texts)
            self.scored += len(new)
            for chunk, text, score in zip(new, texts, scores, strict=True):
                too_long = self.scorer.pair_tokens(question, text) > self.max_length
                self._cache[chunk.chunk_id] = (score, too_long)
        ranked = _order(
            [c.model_copy(update={"score": self._cache[c.chunk_id][0]}) for c in chunks]
        )
        truncated = sorted(c.chunk_id for c in chunks if self._cache[c.chunk_id][1])
        return ranked, truncated
