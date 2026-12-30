"""Fixtures for offline local agent/MCP/HTTP tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from synapse.agent import AgentRuntime
from synapse.config import AgentApiSettings, Settings
from synapse.db.engine import create_db_engine
from synapse.db.migrations import run_migrations


@dataclass
class AgentTestContext:
    runtime: AgentRuntime
    settings: Settings
    engine: Engine
    db_url: str
    token: str


@pytest.fixture
def agent_settings_factory(tmp_path: Path) -> Callable[..., Settings]:
    def _build(
        *,
        token: str = "test-agent-token",
        scopes: list[str] | None = None,
        rate_limit_per_minute: int = 6000,
        rate_limit_burst: int = 1000,
        max_request_bytes: int = 65_536,
        max_response_bytes: int = 262_144,
        audit_enabled: bool = True,
    ) -> Settings:
        db_url = f"sqlite:///{tmp_path / 'agent.db'}"
        return Settings(
            _env_file=None,
            db={"url": db_url},
            report_dir=tmp_path / "reports",
            raw_cache_dir=tmp_path / "raw",
            agent_api=AgentApiSettings(
                auth_token=token,
                scopes=scopes or ["read", "write", "run"],  # type: ignore[arg-type]
                rate_limit_per_minute=rate_limit_per_minute,
                rate_limit_burst=rate_limit_burst,
                max_request_bytes=max_request_bytes,
                max_response_bytes=max_response_bytes,
                audit_enabled=audit_enabled,
            ),
        )

    return _build


@pytest.fixture
def agent_context(
    agent_settings_factory: Callable[..., Settings],
) -> Iterator[AgentTestContext]:
    settings = agent_settings_factory()
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    runtime = AgentRuntime(settings=settings, engine=engine)
    try:
        yield AgentTestContext(
            runtime=runtime,
            settings=settings,
            engine=engine,
            db_url=settings.db.url,
            token=settings.agent_api.auth_token.get_secret_value(),  # type: ignore[union-attr]
        )
    finally:
        runtime.close()
        engine.dispose()


def make_runtime(
    settings: Settings,
    *,
    engine: Engine | None = None,
    clients_factory: Any | None = None,
    llm: Any | None = None,
) -> tuple[AgentRuntime, Engine]:
    if engine is None:
        run_migrations(settings.db.url)
        engine = create_db_engine(settings.db.url)
    runtime = AgentRuntime(
        settings=settings,
        engine=engine,
        clients_factory=clients_factory,
        llm=llm,
    )
    return runtime, engine
