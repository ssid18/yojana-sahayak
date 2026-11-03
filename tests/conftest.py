"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Never reads the developer's .env; all data lives in a temp directory.
    return Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data")
