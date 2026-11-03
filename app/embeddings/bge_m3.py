"""BGE-M3 helpers: token counting, weight download, dense + sparse embedding.

- `load_token_counter` downloads only tokenizer.json, so chunking never needs weights.
- `fetch_weights` downloads exactly the files the PyTorch model needs at the pinned
  revision. The repository's ONNX copy (another ~2.3 GB) and README images are never
  downloaded: FlagEmbedding is always given a local folder, so it cannot fetch the
  whole repository itself.
- `BGEM3Embedder` returns real dense vectors (1024, normalised) and real sparse
  lexical weights (token id -> weight) from one forward pass.

Unit tests use a fake `Embedder`; nothing here runs in tests.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.config import Settings

TokenCounter = Callable[[str], int]
DENSE_DIM = 1024

# Everything BGEM3FlagModel loads from a local folder; nothing else.
WEIGHT_FILES = (
    "config.json",
    "pytorch_model.bin",
    "colbert_linear.pt",  # loaded by FlagEmbedding even though ColBERT vectors are unused
    "sparse_linear.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)


@lru_cache(maxsize=2)
def _tokenizer(model: str, revision: str):  # noqa: ANN202 (tokenizers type, lazy import)
    # Downloads only tokenizer.json (~17 MB) at the pinned revision, never the weights.
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(model, "tokenizer.json", revision=revision))


def load_token_counter(settings: Settings) -> TokenCounter:
    tokenizer = _tokenizer(settings.embedding_model, settings.embedding_revision)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


def fetch_weights(settings: Settings) -> Path:
    """Local snapshot folder of the pinned revision (downloads missing files only)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            settings.embedding_model,
            revision=settings.embedding_revision,
            allow_patterns=list(WEIGHT_FILES),
        )
    )


@dataclass(frozen=True)
class Embedding:
    dense: list[float]
    sparse: dict[int, float]  # token id -> lexical weight


class Embedder(Protocol):
    model_name: str
    revision: str

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]: ...

    def embed_query(self, text: str) -> Embedding: ...


class BGEM3Embedder:
    """BGE-M3 via FlagEmbedding, CPU / fp32 by default (D9)."""

    def __init__(self, settings: Settings, max_length: int = 2048) -> None:
        from FlagEmbedding import BGEM3FlagModel

        self.model_name = settings.embedding_model
        self.revision = settings.embedding_revision
        self.batch_size = settings.embedding_batch_size
        self.max_length = max_length  # longest chunk + header is well below this
        path = fetch_weights(settings)
        self._model = BGEM3FlagModel(
            str(path),
            use_fp16=False,
            devices=settings.embedding_device,
            normalize_embeddings=True,
        )

    def _encode(self, texts: Sequence[str], batch_size: int) -> list[Embedding]:
        out = self._model.encode(
            list(texts),
            batch_size=batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return [
            Embedding(
                dense=[float(x) for x in dense],
                sparse={int(k): float(v) for k, v in weights.items()},
            )
            for dense, weights in zip(out["dense_vecs"], out["lexical_weights"], strict=True)
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return self._encode(texts, self.batch_size)

    def embed_query(self, text: str) -> Embedding:
        return self._encode([text], 1)[0]
