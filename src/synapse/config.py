"""Application configuration loaded from environment variables and ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseModel):
    """Database connection settings."""

    url: str = "sqlite:///./data/synapse.db"


class LLMSettings(BaseModel):
    """LLM provider, budget, and structured-output settings passed to LiteLLM."""

    model: str = "gpt-4o-mini"
    critic_model: str | None = None
    embedding_model: str | None = None
    api_key: SecretStr | None = None
    api_base: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_calls: int = Field(default=50, ge=1)
    max_tokens: int = Field(default=200_000, ge=1)
    max_cost_usd: float | None = Field(default=None, ge=0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    backoff_base_seconds: float = Field(default=1.0, ge=0)
    max_output_tokens: int = Field(default=1500, ge=1)
    structured_output_mode: Literal["auto", "json_schema", "json_object"] = "auto"


class HttpSettings(BaseModel):
    """Shared HTTP client settings."""

    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=4, ge=0)
    backoff_base_seconds: float = Field(default=0.5, ge=0)


class IngestionSettings(BaseModel):
    """Local document upload, parsing, chunking, and corpus limits."""

    upload_dir: Path = Path("./data/uploads")
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    ocr_min_chars: int = Field(default=40, ge=0)
    chunk_chars: int = Field(default=1200, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    max_chunks_per_document: int = Field(default=200, ge=1)
    max_batches_per_document: int = Field(default=20, ge=1)
    max_claims_per_document: int = Field(default=200, ge=1)
    extraction_batch_chars: int = Field(default=6000, ge=500)
    extraction_batch_chunks: int = Field(default=8, ge=1)
    max_evidence_chunks: int = Field(default=8, ge=1)
    semantic_retrieval_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    semantic_min_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_edge_min_similarity: float = Field(default=0.5, ge=0.0, le=1.0)
    semantic_max_neighbors: int = Field(default=5, ge=1, le=50)
    semantic_max_chars: int = Field(default=6000, ge=500)
    max_bridges: int = Field(default=10, ge=1)
    max_patterns: int = Field(default=30, ge=1, le=200)
    max_hypotheses: int = Field(default=3, ge=1)
    max_synthesis_chars: int = Field(default=5000, ge=500)


class PubMedSettings(BaseModel):
    """NCBI E-utilities settings."""

    api_key: SecretStr | None = None
    email: str | None = None
    tool: str = "synapse"
    requests_per_second: float | None = Field(default=None, gt=0)

    @property
    def effective_requests_per_second(self) -> float:
        """Return the configured rate or the NCBI limit implied by API-key presence."""
        if self.requests_per_second is not None:
            return self.requests_per_second
        return 10.0 if self.api_key is not None else 3.0


class PubTatorSettings(BaseModel):
    """PubTator3 annotation service settings."""

    base_url: str = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api"
    requests_per_second: float = Field(default=1.0, gt=0)


class EuropePMCSettings(BaseModel):
    """Europe PMC REST and annotations service settings."""

    base_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    annotations_base_url: str = "https://www.ebi.ac.uk/europepmc/annotations_api"
    requests_per_second: float = Field(default=2.0, gt=0)


AgentScope = Literal["read", "write", "run"]


def _default_agent_scopes() -> list[AgentScope]:
    return ["read"]


class AgentApiSettings(BaseModel):
    """Local agent/MCP/HTTP API authentication, rate-limit, and bound settings."""

    auth_token: SecretStr | None = None
    scopes: list[AgentScope] = Field(default_factory=_default_agent_scopes)
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8765, ge=1, le=65535)
    http_allow_remote: bool = False
    rate_limit_per_minute: int = Field(default=60, ge=1)
    rate_limit_burst: int = Field(default=10, ge=1)
    max_request_bytes: int = Field(default=65_536, ge=128)
    max_result_rows: int = Field(default=100, ge=1, le=1000)
    max_response_bytes: int = Field(default=262_144, ge=128)
    audit_enabled: bool = True

    @field_validator("scopes")
    @classmethod
    def _unique_scopes(cls, value: list[AgentScope]) -> list[AgentScope]:
        deduped: list[AgentScope] = []
        for scope in value:
            if scope not in deduped:
                deduped.append(scope)
        return deduped


class Settings(BaseSettings):
    """Top-level Synapse settings.

    Environment variables use the ``SYNAPSE_`` prefix and ``__`` to address
    nested fields, for example ``SYNAPSE_PUBMED__API_KEY``.
    """

    model_config = SettingsConfigDict(
        env_prefix="SYNAPSE_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    agent_api: AgentApiSettings = Field(default_factory=AgentApiSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    http: HttpSettings = Field(default_factory=HttpSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    pubmed: PubMedSettings = Field(default_factory=PubMedSettings)
    pubtator: PubTatorSettings = Field(default_factory=PubTatorSettings)
    europepmc: EuropePMCSettings = Field(default_factory=EuropePMCSettings)
    raw_cache_dir: Path = Path("./data/raw")
    report_dir: Path = Path("./data/reports")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()


def ensure_runtime_dirs(settings: Settings) -> None:
    """Create directories required for local runtime state."""
    settings.raw_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.ingestion.upload_dir.mkdir(parents=True, exist_ok=True)
    if settings.db.url.startswith("sqlite:///"):
        db_path = Path(settings.db.url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
