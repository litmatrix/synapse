"""Tests for entity aliases and lookup."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from sqlalchemy import func, select

from synapse.db.base import EntityType
from synapse.db.models import Entity
from synapse.db.repositories import EntityRepository
from synapse.db.repositories.entities import normalize_alias


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TNF-alpha", "tnf alpha"),
        ("  TNF__alpha  ", "tnf alpha"),
        ("IL-6", "il 6"),
        ("NF‐κB", "nf κb"),
        ("Café", "café"),
    ],
)
def test_normalize_alias(raw: str, expected: str) -> None:
    assert normalize_alias(raw) == expected


def test_upsert_and_get_entity(entity_repo: EntityRepository) -> None:
    entity = entity_repo.upsert(
        entity_id="NCBIGene:7124",
        name="TNF",
        entity_type=EntityType.GENE,
        source_db="pubtator3",
    )

    assert entity_repo.get("NCBIGene:7124") is entity
    assert entity.entity_type is EntityType.GENE


def test_upsert_updates_existing_entity(
    entity_repo: EntityRepository, make_entity: Callable[..., Entity]
) -> None:
    make_entity("MESH:D1", name="Old name")
    updated = make_entity("MESH:D1", name="New name")

    assert updated.name == "New name"
    total = entity_repo.session.scalar(select(func.count()).select_from(Entity))
    assert total == 1


def test_add_alias_is_idempotent(
    entity_repo: EntityRepository, make_entity: Callable[..., Entity]
) -> None:
    make_entity("MESH:D1")

    first = entity_repo.add_alias("MESH:D1", "TNF-alpha", "pubtator3")
    second = entity_repo.add_alias("MESH:D1", "tnf alpha", "manual")

    assert first.id == second.id
    assert first.normalized_alias == "tnf alpha"
    assert len(entity_repo.list_aliases("MESH:D1")) == 1


def test_add_alias_requires_existing_entity(entity_repo: EntityRepository) -> None:
    with pytest.raises(LookupError):
        entity_repo.add_alias("MESH:missing", "alias", "manual")


def test_resolve_alias_handles_normalization(
    entity_repo: EntityRepository, make_entity: Callable[..., Entity]
) -> None:
    entity = make_entity("MESH:D1")
    entity_repo.add_alias("MESH:D1", "TNF-alpha", "pubtator3")

    assert entity_repo.resolve_alias("  TNF-ALPHA ") == [entity]
    assert entity_repo.resolve_alias("unknown alias") == []


def test_resolve_alias_returns_all_ambiguous_matches(
    entity_repo: EntityRepository, make_entity: Callable[..., Entity]
) -> None:
    first = make_entity("MESH:D1")
    second = make_entity("MESH:D2")
    entity_repo.add_alias("MESH:D1", "ALS", "manual")
    entity_repo.add_alias("MESH:D2", "als", "manual")

    assert [entity.entity_id for entity in entity_repo.resolve_alias("ALS")] == [
        first.entity_id,
        second.entity_id,
    ]
