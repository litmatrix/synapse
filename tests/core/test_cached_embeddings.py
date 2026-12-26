"""Tests for cached embedding lookup and semantic edge construction."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.config import LLMSettings
from synapse.core.embeddings import (
    CachedEmbeddingService,
    EmbeddingTarget,
    cosine_similarity,
    create_embedding_service,
    embedding_content_hash,
)
from synapse.db.engine import session_scope
from synapse.db.models import TextEmbedding


def _target(target_id: str, text: str, kind: str = "paper") -> EmbeddingTarget:
    return EmbeddingTarget(target_kind=kind, target_id=target_id, text=text)


def test_embed_targets_caches_by_content_hash_and_model(engine: Engine) -> None:
    calls: list[list[str]] = []

    def fake_embed(texts: list[str] | tuple[str, ...]) -> list[list[float]]:
        calls.append(list(texts))
        return [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts]

    service = CachedEmbeddingService(
        embedder=fake_embed,
        engine=engine,
        model="embed-v1",
        batch_size=2,
    )
    first = service.embed_targets(
        [_target("101", "alpha"), _target("102", "beta"), _target("101", "alpha")]
    )
    assert first.complete is True
    assert first.provider_called is True
    assert first.missing_keys == []
    assert first.vectors == {
        ("paper", "101"): [1.0, 0.0],
        ("paper", "102"): [0.0, 1.0],
    }
    assert len(calls) == 1
    assert calls[0] == ["alpha", "beta"]

    cached = service.embed_targets([_target("101", "alpha"), _target("102", "beta")])
    assert cached.complete is True
    assert cached.provider_called is False
    assert cached.cached_keys == frozenset({("paper", "101"), ("paper", "102")})
    assert cached.vectors == first.vectors
    assert len(calls) == 1

    # Changed content invalidates the cached row and re-embeds.
    changed = service.embed_targets([_target("101", "alpha changed")])
    assert changed.provider_called is True
    assert changed.vectors[("paper", "101")] == [1.0, 0.0]  # fake embeds "alpha" texts as [1,0]
    with session_scope(engine) as session:
        row = (
            session.query(TextEmbedding)
            .filter_by(target_kind="paper", target_id="101", model="embed-v1")
            .one()
        )
        assert row.content_hash == embedding_content_hash("alpha changed")
        assert session.scalar(select(func.count()).select_from(TextEmbedding)) == 2

    # Different model uses a separate cache entry.
    other_model = CachedEmbeddingService(
        embedder=fake_embed,
        engine=engine,
        model="embed-v2",
    )
    other = other_model.embed_targets([_target("101", "alpha changed")])
    assert other.provider_called is True
    assert len(calls) == 3


def test_embed_targets_gracefully_handles_unavailable_and_provider_errors(engine: Engine) -> None:
    unavailable = CachedEmbeddingService(embedder=None, engine=engine, model="embed-v1")
    result = unavailable.embed_targets([_target("101", "alpha")])
    assert result.vectors == {}
    assert result.missing_keys == [("paper", "101")]
    assert result.errors == ["embedding:unavailable"]
    assert result.provider_called is False

    no_model = CachedEmbeddingService(embedder=lambda texts: [[1.0] for _ in texts], engine=engine)
    assert no_model.available is False
    assert no_model.embed_targets([_target("101", "alpha")]).errors == ["embedding:unavailable"]

    def failing_embed(texts: object) -> list[list[float]]:
        raise RuntimeError("provider down")

    failing = CachedEmbeddingService(
        embedder=failing_embed,
        engine=engine,
        model="embed-v1",
    )
    failed = failing.embed_targets([_target("101", "alpha"), _target("102", "beta")])
    assert failed.vectors == {}
    assert failed.missing_keys == [("paper", "101"), ("paper", "102")]
    assert failed.errors == ["embedding:provider down"]
    assert failed.provider_called is True

    # A cached vector remains usable even if the provider fails for a new target.
    seeded = CachedEmbeddingService(
        embedder=lambda texts: [[1.0, 0.0] for _ in texts],
        engine=engine,
        model="embed-cache",
    )
    assert seeded.embed_targets([_target("101", "alpha")]).vectors == {("paper", "101"): [1.0, 0.0]}

    def fail_new(texts: list[str] | tuple[str, ...]) -> list[list[float]]:
        raise RuntimeError("rate limited")

    partial = CachedEmbeddingService(embedder=fail_new, engine=engine, model="embed-cache")
    partial_result = partial.embed_targets([_target("101", "alpha"), _target("102", "beta")])
    assert partial_result.vectors == {("paper", "101"): [1.0, 0.0]}
    assert partial_result.cached_keys == frozenset({("paper", "101")})
    assert partial_result.missing_keys == [("paper", "102")]
    assert partial_result.errors == ["embedding:rate limited"]


def test_embed_targets_validates_provider_vectors_and_empty_text(engine: Engine) -> None:
    bad_length = CachedEmbeddingService(
        embedder=lambda texts: [[1.0]],
        engine=engine,
        model="embed-v1",
    )
    result = bad_length.embed_targets([_target("101", "a"), _target("102", "b")])
    assert result.errors == ["embedding:embedding provider returned 1 vectors for 2 inputs"]
    assert result.missing_keys == [("paper", "101"), ("paper", "102")]

    inconsistent = CachedEmbeddingService(
        embedder=lambda texts: [[1.0], [1.0, 2.0]],
        engine=engine,
        model="embed-v1",
    )
    result = inconsistent.embed_targets([_target("101", "a"), _target("102", "b")])
    assert result.errors == ["embedding:embedding provider returned inconsistent vector dimensions"]
    assert result.vectors == {}

    empty = CachedEmbeddingService(
        embedder=lambda texts: [[1.0] for _ in texts],
        engine=engine,
        model="embed-v1",
    )
    result = empty.embed_targets([_target("101", "   ", kind="query")])
    assert result.errors == ["embedding:empty_text:query:101"]
    assert result.provider_called is False


def test_semantic_edges_respect_threshold_and_neighbor_cap(engine: Engine) -> None:
    vectors = {
        "a": [1.0, 0.0],
        "b": [1.0, 0.0],
        "c": [0.8, 0.6],
        "d": [0.0, 1.0],
    }
    service = CachedEmbeddingService(
        embedder=lambda texts: [vectors[text] for text in texts],
        engine=engine,
        model="embed-v1",
    )
    targets = [_target(key, key, kind="chunk") for key in sorted(vectors)]
    edges, result = service.semantic_edges(targets, threshold=0.5, max_neighbors=2)

    assert result.errors == []
    pairs = {(edge.source_id, edge.target_id) for edge in edges}
    assert ("a", "b") in pairs
    assert ("a", "c") in pairs
    assert ("b", "c") in pairs
    assert not any("d" in pair for pair in pairs)
    assert all(edge.score >= 0.5 for edge in edges)
    neighbor_counts: dict[str, int] = {}
    for edge in edges:
        neighbor_counts[edge.source_id] = neighbor_counts.get(edge.source_id, 0) + 1
        neighbor_counts[edge.target_id] = neighbor_counts.get(edge.target_id, 0) + 1
    assert max(neighbor_counts.values()) <= 2
    assert edges[0].score >= edges[-1].score
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_create_embedding_service_requires_configured_model(engine: Engine) -> None:
    assert create_embedding_service(settings=LLMSettings(), engine=engine) is None
    service = create_embedding_service(
        settings=LLMSettings(embedding_model="embed-test"),
        engine=engine,
        embedder=lambda texts: [[1.0, 0.0] for _ in texts],
    )
    assert service is not None
    assert service.model == "embed-test"
    assert service.available is True
    with pytest.raises(ValueError, match="batch_size"):
        CachedEmbeddingService(embedder=None, batch_size=0)
