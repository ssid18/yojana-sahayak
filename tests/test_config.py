from pathlib import Path

import pytest

from app.config import PROJECT_ROOT, Settings


def make(**overrides) -> Settings:
    # _env_file=None: tests never read the developer's real .env
    return Settings(_env_file=None, **overrides)


def test_defaults_resolve_paths_against_project_root() -> None:
    s = make()
    assert s.data_dir == PROJECT_ROOT / "data"
    assert s.qdrant_path == PROJECT_ROOT / "data" / "qdrant"
    assert s.manifest_csv == PROJECT_ROOT / "data" / "manifest.csv"
    assert s.sources_csv == PROJECT_ROOT / "data" / "sources.csv"
    assert s.qdrant_url is None


def test_absolute_paths_are_kept(tmp_path: Path) -> None:
    s = make(data_dir=tmp_path)
    assert s.data_dir == tmp_path
    assert s.raw_dir == tmp_path / "raw"


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "3")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    monkeypatch.setenv("QDRANT_URL", "")
    s = make()
    assert s.retrieval_top_k == 3
    assert s.qdrant_collection == "test_collection"
    assert s.qdrant_url is None  # blank means "use local mode"


def test_secrets_are_hidden_in_repr_and_dump() -> None:
    s = make(groq_api_key="gsk_test_not_a_real_key_123456")
    assert "gsk_test_not_a_real_key_123456" not in repr(s)
    assert "gsk_test_not_a_real_key_123456" not in str(s.model_dump())
    assert s.secret_values() == ["gsk_test_not_a_real_key_123456"]


def test_invalid_values_are_rejected() -> None:
    with pytest.raises(ValueError):
        make(log_format="xml")
