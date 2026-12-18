"""Tests for application settings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from synapse.config import Settings, ensure_runtime_dirs

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.db.url == "sqlite:///./data/synapse.db"
    assert settings.pubmed.api_key is None
    assert settings.log_level == "INFO"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", "sqlite:///custom.db")
    monkeypatch.setenv("SYNAPSE_PUBMED__API_KEY", "top-secret")
    monkeypatch.setenv("SYNAPSE_LLM__MAX_CALLS", "5")

    settings = Settings(_env_file=None)

    assert settings.db.url == "sqlite:///custom.db"
    assert settings.pubmed.api_key is not None
    assert settings.pubmed.api_key.get_secret_value() == "top-secret"
    assert settings.llm.max_calls == 5


def test_dotenv_file_is_loaded(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SYNAPSE_LOG_LEVEL=DEBUG\n")

    settings = Settings()

    assert settings.log_level == "DEBUG"


def test_unknown_setting_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, unknown="x")


def test_secrets_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_PUBMED__API_KEY", "super-secret")

    dumped = json.dumps(Settings(_env_file=None).model_dump(mode="json"))

    assert "super-secret" not in dumped
    assert "**********" in dumped


def test_env_example_matches_settings() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert settings.db.url == "sqlite:///./data/synapse.db"
    assert settings.llm.model == "gpt-4o-mini"


def test_ensure_runtime_dirs(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        db={"url": f"sqlite:///{tmp_path}/nested/synapse.db"},
        raw_cache_dir=tmp_path / "raw",
    )

    ensure_runtime_dirs(settings)

    assert (tmp_path / "nested").is_dir()
    assert (tmp_path / "raw").is_dir()
