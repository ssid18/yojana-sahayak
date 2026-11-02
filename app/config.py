"""Application settings, loaded from environment variables and `.env`.

Relative paths are resolved against the project root, so scripts behave the same
no matter which directory they are run from. Settings for ingestion thresholds and
chunking are added in the steps that introduce them.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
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

    # --- Qdrant ---
    # Local (embedded) mode uses `qdrant_path`. Setting `qdrant_url` switches to a
    # Qdrant server (Docker or Cloud) and `qdrant_path` is ignored.
    qdrant_path: Path = Path("data/qdrant")
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "scheme_chunks"

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 8

    # --- Retrieval ---
    retrieval_top_k: int = 8

    # --- LLM ---
    llm_provider: Literal["groq"] = "groq"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3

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
