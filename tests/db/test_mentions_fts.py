"""Tests for paper-entity mentions and cascade behavior."""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.base import EntityType, MentionSource
from synapse.db.models import Entity, Mention, Paper
from synapse.db.repositories import EntityRepository, MentionRepository, PaperRepository


def test_upsert_mention_is_idempotent(
    mention_repo: MentionRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
) -> None:
    paper = make_paper("1")
    make_entity("MESH:D1")

    first = mention_repo.upsert_mention(
        paper_id=paper.id,
        entity_id="MESH:D1",
        source=MentionSource.PUBTATOR3,
        mention_count=1,
        sample_text="fish oil",
    )
    second = mention_repo.upsert_mention(
        paper_id=paper.id,
        entity_id="MESH:D1",
        source=MentionSource.PUBTATOR3,
        mention_count=3,
        confidence=0.8,
    )

    assert first.id == second.id
    assert second.mention_count == 3
    assert second.confidence == 0.8
    assert second.sample_text is None
    assert mention_repo.count_for_entity("MESH:D1") == 1


def test_queries_by_paper_and_entity(
    mention_repo: MentionRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
) -> None:
    paper = make_paper("1")
    other_paper = make_paper("2")
    first = make_entity("MESH:D1")
    second = make_entity("MESH:D2")
    mention_repo.upsert_mention(
        paper_id=paper.id, entity_id=first.entity_id, source=MentionSource.MANUAL
    )
    mention_repo.upsert_mention(
        paper_id=paper.id, entity_id=second.entity_id, source=MentionSource.MANUAL
    )
    mention_repo.upsert_mention(
        paper_id=other_paper.id, entity_id=first.entity_id, source=MentionSource.MANUAL
    )

    assert [e.entity_id for e in mention_repo.entities_for_paper(paper.id)] == [
        "MESH:D1",
        "MESH:D2",
    ]
    assert [p.id for p in mention_repo.papers_for_entity("MESH:D1")] == [
        paper.id,
        other_paper.id,
    ]
    assert mention_repo.count_for_entity("MESH:D1") == 2
    assert mention_repo.count_for_entity("MESH:missing") == 0


def test_deleting_paper_cascades_mentions(
    session: Session,
    paper_repo: PaperRepository,
    mention_repo: MentionRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    paper = make_paper("1")
    make_entity("MESH:D1")
    make_mention(paper, "MESH:D1")

    paper_repo.delete(paper.id)

    total = session.scalar(select(func.count()).select_from(Mention))
    assert total == 0


def test_deleting_entity_cascades_mentions_and_aliases(
    session: Session,
    entity_repo: EntityRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    paper = make_paper("1")
    entity = make_entity("MESH:D1", entity_type=EntityType.CHEMICAL)
    entity_repo.add_alias("MESH:D1", "test", "manual")
    make_mention(paper, "MESH:D1")

    session.delete(entity)
    session.flush()

    total = session.scalar(select(func.count()).select_from(Mention))
    assert total == 0
    assert entity_repo.list_aliases("MESH:D1") == []
