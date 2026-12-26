"""Tests for the generic cached text-embedding repository."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.models import TextEmbedding
from synapse.db.repositories import EmbeddingRepository


def test_embedding_repository_roundtrip_upsert_and_delete(session: Session) -> None:
    repo = EmbeddingRepository(session)
    created = repo.upsert(
        target_kind="paper",
        target_id="101",
        model="embed-v1",
        vector=[1.0, 0.0],
        content_hash="hash-1",
    )
    session.flush()
    assert created.dimensions == 2
    assert created.vector == [1.0, 0.0]
    assert created.content_hash == "hash-1"

    fetched = repo.get("paper", "101", "embed-v1")
    assert fetched is not None
    assert fetched.id == created.id

    updated = repo.upsert(
        target_kind="paper",
        target_id="101",
        model="embed-v1",
        vector=[0.25, 0.5, 0.25],
        content_hash="hash-2",
    )
    session.flush()
    assert updated.id == created.id
    assert updated.dimensions == 3
    assert updated.vector == [0.25, 0.5, 0.25]
    assert updated.content_hash == "hash-2"

    repo.upsert(
        target_kind="paper",
        target_id="102",
        model="embed-v1",
        vector=[0.0, 1.0],
        content_hash="hash-3",
    )
    repo.upsert(
        target_kind="chunk",
        target_id="101",
        model="embed-v1",
        vector=[1.0, 1.0],
        content_hash="hash-4",
    )
    repo.upsert(
        target_kind="paper",
        target_id="101",
        model="embed-v2",
        vector=[0.5, 0.5],
        content_hash="hash-5",
    )
    session.flush()

    many = repo.get_many("paper", ["101", "102", "missing", "101"], "embed-v1")
    assert set(many) == {"101", "102"}
    assert many["101"].content_hash == "hash-2"
    assert repo.get_many("paper", [], "embed-v1") == {}
    assert repo.get("paper", "101", "missing") is None
    assert repo.get("chunk", "101", "embed-v1") is not None
    assert session.scalar(select(func.count()).select_from(TextEmbedding)) == 4

    assert repo.delete("paper", "101", "embed-v2") is True
    assert repo.delete("paper", "101", "embed-v2") is False
    assert repo.get("paper", "101", "embed-v2") is None
    assert session.scalar(select(func.count()).select_from(TextEmbedding)) == 3
