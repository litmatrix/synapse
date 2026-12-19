"""Tests for scoped co-occurrence materialization."""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.models import Entity, EntityCooccurrence, Mention, Paper
from synapse.db.repositories import CooccurrenceRepository, MentionRepository
from synapse.db.repositories.cooccurrence import canonical_pair


def _seed(
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> dict[str, Paper]:
    for index in range(1, 5):
        make_entity(f"MESH:D{index}")
    papers = {f"p{index}": make_paper(str(index)) for index in range(1, 6)}
    layout = {
        "p1": ["MESH:D1", "MESH:D2", "MESH:D3"],
        "p2": ["MESH:D1", "MESH:D2"],
        "p3": ["MESH:D2", "MESH:D3"],
        "p4": ["MESH:D1", "MESH:D4"],
        "p5": ["MESH:D1"],
    }
    for paper_key, entity_ids in layout.items():
        for entity_id in entity_ids:
            make_mention(papers[paper_key], entity_id)
    return papers


def test_canonical_pair_orders_ids() -> None:
    assert canonical_pair("MESH:D2", "MESH:D1") == ("MESH:D1", "MESH:D2")
    assert canonical_pair("MESH:D1", "MESH:D2") == ("MESH:D1", "MESH:D2")


def test_rebuild_computes_pair_counts(
    session: Session,
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    _seed(make_paper, make_entity, make_mention)

    pairs = cooccurrence_repo.rebuild("all")

    assert pairs == 4
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D2") == 2
    assert cooccurrence_repo.lookup("all", "MESH:D2", "MESH:D1") == 2
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D3") == 1
    assert cooccurrence_repo.lookup("all", "MESH:D2", "MESH:D3") == 2
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D4") == 1
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D1") == 0
    assert cooccurrence_repo.lookup("all", "MESH:D3", "MESH:D4") == 0

    rows = session.scalars(
        select(EntityCooccurrence).where(EntityCooccurrence.scope_key == "all")
    ).all()
    assert all(row.entity_a_id < row.entity_b_id for row in rows)
    assert all(row.paper_count >= 1 for row in rows)


def test_top_pairs_orders_by_count_then_ids(
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    _seed(make_paper, make_entity, make_mention)
    cooccurrence_repo.rebuild("all")

    top = cooccurrence_repo.top_pairs("all", limit=2)

    assert [(row.entity_a_id, row.entity_b_id, row.paper_count) for row in top] == [
        ("MESH:D1", "MESH:D2", 2),
        ("MESH:D2", "MESH:D3", 2),
    ]
    assert cooccurrence_repo.top_pairs("missing-scope") == []


def test_rebuild_is_scoped_and_idempotent(
    session: Session,
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    papers = _seed(make_paper, make_entity, make_mention)
    cooccurrence_repo.rebuild("all")

    subset = [papers["p1"].id, papers["p2"].id]
    assert cooccurrence_repo.rebuild("subset", subset) == 3
    assert cooccurrence_repo.lookup("subset", "MESH:D1", "MESH:D2") == 2
    assert cooccurrence_repo.lookup("subset", "MESH:D1", "MESH:D3") == 1
    assert cooccurrence_repo.lookup("subset", "MESH:D2", "MESH:D3") == 1
    assert cooccurrence_repo.lookup("subset", "MESH:D1", "MESH:D4") == 0
    assert cooccurrence_repo.lookup("all", "MESH:D2", "MESH:D3") == 2
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D4") == 1

    assert cooccurrence_repo.rebuild("subset", subset) == 3
    total = session.scalar(
        select(func.count())
        .select_from(EntityCooccurrence)
        .where(EntityCooccurrence.scope_key == "subset")
    )
    assert total == 3


def test_rebuild_with_empty_corpus(
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    _seed(make_paper, make_entity, make_mention)

    assert cooccurrence_repo.rebuild("empty", []) == 0
    assert cooccurrence_repo.lookup("empty", "MESH:D1", "MESH:D2") == 0


def test_papers_for_pair_respects_corpus_filter(
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    papers = _seed(make_paper, make_entity, make_mention)
    p1, p2 = papers["p1"].id, papers["p2"].id

    assert cooccurrence_repo.papers_for_pair("MESH:D1", "MESH:D2") == [p1, p2]
    assert cooccurrence_repo.papers_for_pair("MESH:D2", "MESH:D1") == [p1, p2]
    assert cooccurrence_repo.papers_for_pair("MESH:D1", "MESH:D2", [p2, p1]) == [p1, p2]
    assert cooccurrence_repo.papers_for_pair("MESH:D1", "MESH:D2", [p2]) == [p2]
    assert cooccurrence_repo.papers_for_pair("MESH:D1", "MESH:D2", []) == []
    assert cooccurrence_repo.papers_for_pair("MESH:D1", "MESH:D1") == []


def test_deleting_entity_removes_cooccurrence_rows(
    session: Session,
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    _seed(make_paper, make_entity, make_mention)
    cooccurrence_repo.rebuild("all")
    entity = session.get(Entity, "MESH:D4")
    assert entity is not None

    session.delete(entity)
    session.flush()

    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D4") == 0
    remaining = session.scalar(
        select(func.count())
        .select_from(EntityCooccurrence)
        .where(EntityCooccurrence.scope_key == "all")
    )
    assert remaining == 3


def test_mention_repo_is_single_source_of_truth(
    mention_repo: MentionRepository,
    cooccurrence_repo: CooccurrenceRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
    make_mention: Callable[..., Mention],
) -> None:
    paper = make_paper("1")
    make_entity("MESH:D1")
    make_entity("MESH:D2")
    make_mention(paper, "MESH:D1")
    make_mention(paper, "MESH:D2")

    cooccurrence_repo.rebuild("all")

    assert mention_repo.count_for_entity("MESH:D1") == 1
    assert cooccurrence_repo.lookup("all", "MESH:D1", "MESH:D2") == 1
