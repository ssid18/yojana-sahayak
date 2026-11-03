"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Never reads the developer's .env; all data, including Qdrant storage, lives in a
    # temp directory (never the real data/qdrant).
    return Settings(
        _env_file=None,
        app_env="test",
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "qdrant",
        qdrant_url=None,
    )
