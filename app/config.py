"""Application settings, loaded from environment variables and `.env`.

Relative paths are resolved against the project root, so scripts behave the same
no matter which directory they are run from.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_name: str = "yojana-sahayak"
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    # --- Data paths ---
    data_dir: Path = Path("data")

    # --- Ingestion: download ---
    download_timeout_s: float = 60.0
    download_max_mb: int = 100

    # --- Ingestion: parsing ---
    # Per document; on timeout PyMuPDF takes over. 900 s was too tight for the 158-page
    # PMAY-G framework on a busy CPU (one run took ~12 min, the next timed out).
    docling_timeout_s: float = 1800.0

    # --- Ingestion: quality gate ---
    # A page with fewer non-whitespace characters than this counts as empty.
    gate_empty_page_min_chars: int = 20
    # Hard failure above this share of empty pages; any empty page below it is a warning.
    gate_max_empty_page_ratio: float = 0.10
    # Hard failure if average non-whitespace characters per page is below this.
    gate_min_chars_per_page: int = 200
    # Share of Devanagari among all letters: at/above `hindi_only` -> hard failure
    # (Hindi-only docs are excluded in week 1); at/above `bilingual` -> warning.
    gate_hindi_only_ratio: float = 0.5
    gate_bilingual_ratio: float = 0.05

    # --- Qdrant ---
    # Local (embedded) mode uses `qdrant_path`. Setting `qdrant_url` switches to a
    # Qdrant server (Docker or Cloud) and `qdrant_path` is ignored.
    qdrant_path: Path = Path("data/qdrant")
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "scheme_chunks"

    # --- Chunking ---
    chunk_max_tokens: int = 400  # body tokens per chunk (context header not counted)
    table_intro_max_tokens: int = 80  # longest caption/intro line kept with a table
    heading_max_tokens: int = 25  # longer "headings" are mis-detected paragraphs -> prose
    tiny_section_tokens: int = 50  # sibling sections below this are merged (up to the budget)
    list_overflow_ratio: float = 0.10  # a list + its lead-in may exceed the budget by this much

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-m3"
    # Pinned Hugging Face revision: tokenizer (chunk boundaries) and weights must not drift.
    embedding_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 8

    # --- Retrieval ---
    retrieval_top_k: int = 8  # final passages given to the LLM
    # Unscoped / multi-scheme questions: top N per scheme_id, then merged; every scheme
    # queried keeps at least `retrieval_min_per_scheme` chunks in the final set.
    retrieval_per_scheme_k: int = 3
    retrieval_min_per_scheme: int = 1
    # dense: BGE-M3 dense vectors only (the default). hybrid: dense and sparse (BGE-M3
    # lexical weights) searches per scheme, merged with Reciprocal Rank Fusion.
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    retrieval_rerank: bool = False  # rerank each scheme's candidates with the reranker
    # Candidates per scheme taken from each search before fusion and reranking.
    retrieval_candidates_k: int = 20
    retrieval_rrf_k: int = 60  # RRF score = sum over the searches of 1 / (k + rank)

    # --- Reranker (cross-encoder; loaded only when retrieval_rerank is true) ---
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    reranker_max_length: int = 1024  # question + passage tokens; longer pairs are truncated
    reranker_batch_size: int = 8

    # --- LLM ---
    llm_provider: Literal["groq"] = "groq"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3  # transport retries (429/5xx/network), not answer retries
    llm_reasoning_effort: Literal["low", "medium", "high"] = "medium"
    llm_max_completion_tokens: int = 2048
    # Answer prompt in app/prompts/<version>.md (older versions stay in the repo).
    llm_prompt_version: Literal["answer_v1", "answer_v2"] = "answer_v2"

    # --- Router: labels each new chat message (same model, its own effort and limit) ---
    router_prompt_version: Literal["router_v1", "router_v2"] = "router_v2"
    router_reasoning_effort: Literal["low", "medium", "high"] = "low"
    router_max_completion_tokens: int = Field(default=1024, ge=64)

    # --- Chat ---
    # Sessions live in memory only and are forgotten after this much inactivity.
    chat_session_idle_minutes: int = Field(default=30, ge=1)
    # Bot questions per eligibility check, counting repeats and the scheme question.
    chat_max_questions: int = Field(default=20, ge=1)

    @model_validator(mode="after")
    def _retrieval_limits(self) -> "Settings":
        if not (1 <= self.retrieval_min_per_scheme <= self.retrieval_per_scheme_k):
            raise ValueError("need 1 <= retrieval_min_per_scheme <= retrieval_per_scheme_k")
        if self.retrieval_per_scheme_k > self.retrieval_top_k:
            raise ValueError("retrieval_per_scheme_k must not exceed retrieval_top_k")
        if self.retrieval_candidates_k < self.retrieval_per_scheme_k:
            raise ValueError("retrieval_candidates_k must be at least retrieval_per_scheme_k")
        if self.retrieval_rrf_k < 1:
            raise ValueError("retrieval_rrf_k must be at least 1")
        if self.reranker_max_length < 64 or self.reranker_batch_size < 1:
            raise ValueError("need reranker_max_length >= 64 and reranker_batch_size >= 1")
        return self

    @field_validator("data_dir", "qdrant_path")
    @classmethod
    def _resolve_against_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("qdrant_url")
    @classmethod
    def _blank_url_is_none(cls, value: str | None) -> str | None:
        return value or None

    # Derived data locations (fixed layout under data_dir).
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def sources_csv(self) -> Path:
        return self.data_dir / "sources.csv"

    @property
    def manifest_csv(self) -> Path:
        return self.data_dir / "manifest.csv"

    @property
    def index_meta_path(self) -> Path:
        return self.data_dir / "index_meta.json"

    def secret_values(self) -> list[str]:
        """Plain values of all configured secrets, used only for log masking."""
        secrets = (self.groq_api_key, self.qdrant_api_key)
        return [s.get_secret_value() for s in secrets if s and s.get_secret_value()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
