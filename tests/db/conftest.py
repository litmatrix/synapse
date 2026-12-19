"""Fixtures for database tests using migrated temporary SQLite files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.db.base import EntityType, MentionSource, PaperSource
from synapse.db.engine import create_db_engine, create_session_factory
from synapse.db.migrations import run_migrations
from synapse.db.models import Entity, Mention, Paper
from synapse.db.repositories import (
    BridgeRepository,
    CooccurrenceRepository,
    EntityRepository,
    HttpCacheRepository,
    HypothesisRepository,
    LLMCallRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test.db'}"


@pytest.fixture
def migrated_db_url(db_url: str) -> str:
    run_migrations(db_url)
    return db_url


@pytest.fixture
def engine(migrated_db_url: str) -> Iterator[Engine]:
    eng = create_db_engine(migrated_db_url)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    factory = create_session_factory(engine)
    with factory() as db_session:
        yield db_session
        db_session.rollback()


@pytest.fixture
def paper_repo(session: Session) -> PaperRepository:
    return PaperRepository(session)


@pytest.fixture
def entity_repo(session: Session) -> EntityRepository:
    return EntityRepository(session)


@pytest.fixture
def mention_repo(session: Session) -> MentionRepository:
    return MentionRepository(session)


@pytest.fixture
def cooccurrence_repo(session: Session) -> CooccurrenceRepository:
    return CooccurrenceRepository(session)


@pytest.fixture
def run_repo(session: Session) -> RunRepository:
    return RunRepository(session)


@pytest.fixture
def bridge_repo(session: Session) -> BridgeRepository:
    return BridgeRepository(session)


@pytest.fixture
def hypothesis_repo(session: Session) -> HypothesisRepository:
    return HypothesisRepository(session)


@pytest.fixture
def http_cache_repo(session: Session) -> HttpCacheRepository:
    return HttpCacheRepository(session)


@pytest.fixture
def llm_call_repo(session: Session) -> LLMCallRepository:
    return LLMCallRepository(session)


@pytest.fixture
def make_paper(paper_repo: PaperRepository) -> Callable[..., Paper]:
    def _make(source_id: str = "1", **overrides: Any) -> Paper:
        defaults: dict[str, Any] = {
            "source": PaperSource.PUBMED,
            "source_id": source_id,
            "title": f"Paper {source_id}",
            "abstract": "An abstract.",
            "pub_year": 2020,
        }
        defaults.update(overrides)
        return paper_repo.upsert(**defaults)

    return _make


@pytest.fixture
def make_entity(entity_repo: EntityRepository) -> Callable[..., Entity]:
    def _make(entity_id: str = "MESH:D1", **overrides: Any) -> Entity:
        defaults: dict[str, Any] = {
            "entity_id": entity_id,
            "name": f"Entity {entity_id}",
            "entity_type": EntityType.CHEMICAL,
            "source_db": "manual",
        }
        defaults.update(overrides)
        return entity_repo.upsert(**defaults)

    return _make


@pytest.fixture
def make_mention(mention_repo: MentionRepository) -> Callable[..., Mention]:
    def _make(paper: Paper, entity_id: str, **overrides: Any) -> Mention:
        defaults: dict[str, Any] = {
            "paper_id": paper.id,
            "entity_id": entity_id,
            "source": MentionSource.MANUAL,
        }
        defaults.update(overrides)
        return mention_repo.upsert_mention(**defaults)

    return _make
