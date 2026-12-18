"""Tests for the paper repository and FTS5 search."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from synapse.db.base import PaperSource, utcnow
from synapse.db.models import Paper
from synapse.db.repositories import PaperRepository
from synapse.db.repositories.papers import compute_content_hash


def test_upsert_inserts_paper(paper_repo: PaperRepository) -> None:
    paper = paper_repo.upsert(
        source=PaperSource.PUBMED,
        source_id="12345",
        title="Fish oil in Raynaud's syndrome",
        abstract="Blood viscosity decreased.",
        pmid="12345",
        doi="10.1000/example",
        authors=["Ada Lovelace"],
        mesh_terms=["Fish Oils"],
        journal="Lancet",
        pub_year=1986,
    )

    stored = paper_repo.get(paper.id)
    assert stored is not None
    assert stored.source_id == "12345"
    assert stored.pub_year == 1986
    assert stored.authors == ["Ada Lovelace"]
    assert stored.content_hash == compute_content_hash(
        "Fish oil in Raynaud's syndrome", "Blood viscosity decreased."
    )
    assert paper_repo.count() == 1
    assert paper_repo.get_by_source_id(PaperSource.PUBMED, "12345") is paper


def test_upsert_updates_without_duplicating(
    paper_repo: PaperRepository, make_paper: Callable[..., Paper]
) -> None:
    original = make_paper("123", title="Old title", abstract="Old abstract", pub_year=1980)
    original_hash = original.content_hash

    updated = make_paper("123", title="New title", abstract="New abstract", pub_year=1981)

    assert updated.id == original.id
    assert paper_repo.count() == 1
    assert updated.title == "New title"
    assert updated.abstract == "New abstract"
    assert updated.pub_year == 1981
    assert updated.content_hash != original_hash


def test_same_source_id_allowed_across_sources(
    paper_repo: PaperRepository, make_paper: Callable[..., Paper]
) -> None:
    pubmed = make_paper("123", source=PaperSource.PUBMED)
    europepmc = make_paper("123", source=PaperSource.EUROPEPMC)

    assert pubmed.id != europepmc.id
    assert paper_repo.count() == 2


def test_duplicate_source_and_source_id_rejected(
    session: Session, make_paper: Callable[..., Paper]
) -> None:
    make_paper("123")
    duplicate = Paper(
        source=PaperSource.PUBMED,
        source_id="123",
        title="Duplicate",
        content_hash=compute_content_hash("Duplicate", None),
        fetched_at=utcnow(),
    )
    session.add(duplicate)

    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_search_fts_tracks_inserts_updates_and_deletes(
    paper_repo: PaperRepository, make_paper: Callable[..., Paper]
) -> None:
    fish = make_paper(
        "1",
        title="Fish oil and blood viscosity in Raynaud's syndrome",
        abstract="A trial of dietary fish oil.",
    )
    make_paper("2", title="Magnesium and migraine", abstract="Magnesium prophylaxis.")
    make_paper("3", title="Unrelated paper", abstract="Nothing to see here.")

    assert [p.id for p in paper_repo.search_fts("fish oil")] == [fish.id]
    assert [p.id for p in paper_repo.search_fts("raynaud")] == [fish.id]
    assert len(paper_repo.search_fts("magnesium")) == 1

    paper_repo.upsert(
        source=PaperSource.PUBMED,
        source_id="1",
        title="Curcumin and inflammation",
        abstract="No fish here.",
    )
    assert paper_repo.search_fts("fish oil") == []
    assert [p.id for p in paper_repo.search_fts("curcumin")] == [fish.id]

    assert paper_repo.delete(fish.id) is True
    assert paper_repo.search_fts("curcumin") == []
    assert paper_repo.get(fish.id) is None
    assert paper_repo.delete(fish.id) is False


def test_search_fts_sanitizes_queries(
    paper_repo: PaperRepository, make_paper: Callable[..., Paper]
) -> None:
    make_paper("1", title="Fish oil and blood viscosity", abstract="Trial.")

    assert [p.title for p in paper_repo.search_fts('fish" (oil) AND *')] == [
        "Fish oil and blood viscosity"
    ]
    assert paper_repo.search_fts('""" () **') == []
    assert paper_repo.search_fts("") == []


def test_get_many_and_limit(paper_repo: PaperRepository) -> None:
    first = paper_repo.upsert(
        source=PaperSource.PUBMED, source_id="1", title="Alpha unique", abstract=None
    )
    second = paper_repo.upsert(
        source=PaperSource.PUBMED, source_id="2", title="Beta unique", abstract=None
    )

    assert [p.id for p in paper_repo.get_many([second.id, first.id])] == [
        first.id,
        second.id,
    ]
    assert paper_repo.get_many([]) == []
    assert len(paper_repo.search_fts("unique", limit=1)) == 1
