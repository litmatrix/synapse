"""Tests for session scope, UTC handling, and engine helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import StatementError

from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, create_session_factory, session_scope
from synapse.db.models import Paper
from synapse.db.repositories import PaperRepository


def test_session_scope_commits(engine: Engine) -> None:
    with session_scope(engine) as session:
        PaperRepository(session).upsert(
            source=PaperSource.PUBMED, source_id="1", title="Committed", abstract=None
        )

    factory = create_session_factory(engine)
    with factory() as session:
        paper = session.scalar(select(Paper).where(Paper.source_id == "1"))
        assert paper is not None
        assert paper.title == "Committed"


def test_session_scope_rolls_back_on_error(engine: Engine) -> None:
    with pytest.raises(RuntimeError), session_scope(engine) as session:
        PaperRepository(session).upsert(
            source=PaperSource.PUBMED, source_id="1", title="Rolled back", abstract=None
        )
        raise RuntimeError("boom")

    factory = create_session_factory(engine)
    with factory() as session:
        assert session.scalar(select(Paper)) is None


def test_utc_datetime_roundtrip(engine: Engine) -> None:
    local_tz = timezone(timedelta(hours=7))
    local_time = datetime(2024, 5, 6, 12, 0, tzinfo=local_tz)

    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="1",
            title="Timezones",
            abstract=None,
            fetched_at=local_time,
        )
        paper_id = paper.id

    factory = create_session_factory(engine)
    with factory() as session:
        loaded = session.get(Paper, paper_id)
        assert loaded is not None
        assert loaded.fetched_at.tzinfo is UTC
        assert loaded.fetched_at == local_time
        assert loaded.created_at.tzinfo is UTC
        assert loaded.updated_at.tzinfo is UTC


def test_naive_datetime_rejected(engine: Engine) -> None:
    with pytest.raises(StatementError), session_scope(engine) as session:
        PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="1",
            title="Naive",
            abstract=None,
            fetched_at=datetime(2024, 1, 1),
        )


def test_in_memory_engine_enables_foreign_keys() -> None:
    engine = create_db_engine("sqlite:///:memory:")
    try:
        with engine.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
    finally:
        engine.dispose()
