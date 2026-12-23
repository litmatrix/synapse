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
    monkeypatch.setenv("SYNAPSE_LLM__API_KEY", "llm-secret")

    dumped = json.dumps(Settings(_env_file=None).model_dump(mode="json"))

    assert "super-secret" not in dumped
    assert "llm-secret" not in dumped
    assert "**********" in dumped


def test_env_example_matches_settings() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert settings.db.url == "sqlite:///./data/synapse.db"
    assert settings.llm.model == "gpt-4o-mini"
    assert settings.llm.max_output_tokens == 1500
    assert settings.llm.structured_output_mode == "auto"
    assert settings.ingestion.upload_dir == Path("./data/uploads")
    assert settings.ingestion.chunk_chars == 1200
    assert settings.http.timeout_seconds == 30.0
    assert settings.report_dir == Path("./data/reports")
    assert settings.pubtator.requests_per_second == 1.0
    assert settings.europepmc.requests_per_second == 2.0


def test_http_and_europepmc_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.http.timeout_seconds == 30.0
    assert settings.http.max_retries == 4
    assert settings.http.backoff_base_seconds == 0.5
    assert settings.pubmed.tool == "synapse"
    assert settings.pubtator.requests_per_second == 1.0
    assert settings.llm.timeout_seconds == 60.0
    assert settings.llm.max_retries == 3
    assert settings.llm.backoff_base_seconds == 1.0
    assert settings.llm.max_output_tokens == 1500
    assert settings.llm.critic_model is None
    assert settings.llm.api_key is None
    assert settings.llm.api_base is None
    assert settings.llm.max_cost_usd is None
    assert settings.ingestion.upload_dir == Path("./data/uploads")
    assert settings.ingestion.max_upload_bytes == 50 * 1024 * 1024
    assert settings.ingestion.ocr_min_chars == 40
    assert settings.ingestion.chunk_chars == 1200
    assert settings.ingestion.chunk_overlap == 200
    assert settings.ingestion.max_chunks_per_document == 200
    assert settings.ingestion.max_hypotheses == 3
    assert settings.llm.structured_output_mode == "auto"
    assert settings.europepmc.base_url == "https://www.ebi.ac.uk/europepmc/webservices/rest"
    assert (
        settings.europepmc.annotations_base_url == "https://www.ebi.ac.uk/europepmc/annotations_api"
    )


def test_pubmed_effective_rate() -> None:
    assert Settings(_env_file=None).pubmed.effective_requests_per_second == 3.0

    with_key = Settings(_env_file=None, pubmed={"api_key": "secret"})
    assert with_key.pubmed.effective_requests_per_second == 10.0

    overridden = Settings(
        _env_file=None,
        pubmed={"api_key": "secret", "requests_per_second": 2.0},
    )
    assert overridden.pubmed.effective_requests_per_second == 2.0


def test_llm_settings_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_LLM__CRITIC_MODEL", "claude-critic")
    monkeypatch.setenv("SYNAPSE_LLM__API_KEY", "provider-secret")
    monkeypatch.setenv("SYNAPSE_LLM__API_BASE", "https://llm.example.test/v1")
    monkeypatch.setenv("SYNAPSE_LLM__STRUCTURED_OUTPUT_MODE", "json_object")
    monkeypatch.setenv("SYNAPSE_LLM__MAX_RETRIES", "0")
    monkeypatch.setenv("SYNAPSE_LLM__MAX_COST_USD", "0.5")

    settings = Settings(_env_file=None)

    assert settings.llm.critic_model == "claude-critic"
    assert settings.llm.api_key is not None
    assert settings.llm.api_key.get_secret_value() == "provider-secret"
    assert settings.llm.api_base == "https://llm.example.test/v1"
    assert settings.llm.structured_output_mode == "json_object"
    assert settings.llm.max_retries == 0
    assert settings.llm.max_cost_usd == 0.5


def test_http_settings_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_HTTP__TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("SYNAPSE_HTTP__MAX_RETRIES", "1")
    monkeypatch.setenv("SYNAPSE_EUROPEPMC__REQUESTS_PER_SECOND", "5")

    settings = Settings(_env_file=None)

    assert settings.http.timeout_seconds == 12.5
    assert settings.http.max_retries == 1
    assert settings.europepmc.requests_per_second == 5.0


def test_ensure_runtime_dirs(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        db={"url": f"sqlite:///{tmp_path}/nested/synapse.db"},
        raw_cache_dir=tmp_path / "raw",
        ingestion={"upload_dir": tmp_path / "uploads"},
    )

    ensure_runtime_dirs(settings)

    assert (tmp_path / "nested").is_dir()
    assert (tmp_path / "raw").is_dir()
    assert (tmp_path / "uploads").is_dir()
