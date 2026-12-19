"""Fixtures for source client tests."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.db.engine import create_db_engine, create_session_factory
from synapse.db.migrations import run_migrations
from synapse.db.repositories.cache import HttpCacheRepository

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


@dataclass
class FakeClock:
    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def db_session(tmp_path: Path) -> Iterator[Session]:
    url = f"sqlite:///{tmp_path / 'clients.db'}"
    run_migrations(url)
    engine = create_db_engine(url)
    factory = create_session_factory(engine)
    try:
        with factory() as session:
            yield session
            session.rollback()
    finally:
        engine.dispose()


@pytest.fixture
def cache_repo(db_session: Session) -> HttpCacheRepository:
    return HttpCacheRepository(db_session)


@pytest.fixture
def llm_engine(tmp_path: Path) -> Iterator[Engine]:
    url = f"sqlite:///{tmp_path / 'llm.db'}"
    run_migrations(url)
    eng = create_db_engine(url)
    yield eng
    eng.dispose()
