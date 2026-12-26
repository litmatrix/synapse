"""Cached embedding lookup, similarity helpers, and semantic graph edges."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from synapse.clients.embeddings import EmbeddingClient
from synapse.config import LLMSettings
from synapse.db.engine import session_scope
from synapse.db.repositories import EmbeddingRepository

EmbeddingFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]
EmbeddingKey = tuple[str, str]


@dataclass(frozen=True)
class EmbeddingTarget:
    """One text unit to embed, identified by kind and stable id."""

    target_kind: str
    target_id: str
    text: str


@dataclass(frozen=True)
class EmbeddingLookupResult:
    """Cached embedding lookup with explicit misses and graceful errors."""

    model: str | None
    vectors: dict[EmbeddingKey, list[float]] = field(default_factory=dict)
    cached_keys: frozenset[EmbeddingKey] = frozenset()
    missing_keys: list[EmbeddingKey] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    provider_called: bool = False

    @property
    def complete(self) -> bool:
        return not self.missing_keys and not self.errors


class SemanticEdge(BaseModel):
    """One weighted semantic similarity edge between embedded targets."""

    source_kind: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    target_kind: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    score: float = Field(ge=-1.0, le=1.0)
    model: str = Field(min_length=1)


def embedding_content_hash(text: str) -> str:
    """Return the content hash used to invalidate cached embeddings."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity in [-1, 1], or 0 for empty/mismatched vectors."""
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    value = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, value))


def _vector_list(raw_vector: Any) -> list[float] | None:
    if not isinstance(raw_vector, Sequence) or isinstance(raw_vector, (str, bytes)):
        return None
    values: list[float] = []
    for value in raw_vector:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        values.append(number)
    return values or None


class CachedEmbeddingService:
    """Embed texts through a provider while reusing content-hash-aware DB cache."""

    def __init__(
        self,
        *,
        embedder: EmbeddingFn | None,
        engine: Engine | None = None,
        model: str | None = None,
        batch_size: int = 64,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._embedder = embedder
        self._engine = engine
        self._model = model.strip() if model and model.strip() else None
        self._batch_size = batch_size

    @property
    def model(self) -> str | None:
        return self._model

    @property
    def available(self) -> bool:
        return self._embedder is not None and self._model is not None

    def _cache_get(
        self,
        targets: dict[EmbeddingKey, str],
        content_hashes: dict[EmbeddingKey, str],
        model: str,
    ) -> tuple[dict[EmbeddingKey, list[float]], frozenset[EmbeddingKey]]:
        if self._engine is None:
            return {}, frozenset()
        cached: dict[EmbeddingKey, list[float]] = {}
        cached_keys: set[EmbeddingKey] = set()
        ids_by_kind: dict[str, list[str]] = defaultdict(list)
        for kind, target_id in targets:
            ids_by_kind[kind].append(target_id)
        with session_scope(self._engine) as session:
            repo = EmbeddingRepository(session)
            for kind in sorted(ids_by_kind):
                rows = repo.get_many(kind, sorted(ids_by_kind[kind]), model)
                for target_id, row in rows.items():
                    key = (kind, target_id)
                    if row.content_hash != content_hashes.get(key):
                        continue
                    vector = _vector_list(row.vector)
                    if vector is None:
                        continue
                    cached[key] = vector
                    cached_keys.add(key)
        return cached, frozenset(cached_keys)

    def _cache_upsert(
        self,
        vectors: dict[EmbeddingKey, list[float]],
        content_hashes: dict[EmbeddingKey, str],
        model: str,
    ) -> None:
        if self._engine is None or not vectors:
            return
        with session_scope(self._engine) as session:
            repo = EmbeddingRepository(session)
            for (kind, target_id), vector in sorted(vectors.items()):
                repo.upsert(
                    target_kind=kind,
                    target_id=target_id,
                    model=model,
                    vector=vector,
                    content_hash=content_hashes[(kind, target_id)],
                )

    def embed_targets(
        self,
        targets: Sequence[EmbeddingTarget],
        *,
        model: str | None = None,
    ) -> EmbeddingLookupResult:
        """Return vectors for targets, calling the provider only for cache misses."""
        resolved_model = model.strip() if model and model.strip() else self._model
        unique_targets: dict[EmbeddingKey, str] = {}
        for target in sorted(
            targets, key=lambda item: (item.target_kind, item.target_id, item.text)
        ):
            unique_targets.setdefault((target.target_kind, target.target_id), target.text)
        all_keys = sorted(unique_targets)
        if not self.available or resolved_model is None or self._embedder is None:
            return EmbeddingLookupResult(
                model=resolved_model,
                missing_keys=all_keys,
                errors=["embedding:unavailable"],
            )

        content_hashes: dict[EmbeddingKey, str] = {}
        non_empty_targets: dict[EmbeddingKey, str] = {}
        errors: list[str] = []
        for key in all_keys:
            text = unique_targets[key]
            if not text.strip():
                errors.append(f"embedding:empty_text:{key[0]}:{key[1]}")
                continue
            content_hashes[key] = embedding_content_hash(text)
            non_empty_targets[key] = text

        cached, cached_keys = self._cache_get(non_empty_targets, content_hashes, resolved_model)
        vectors: dict[EmbeddingKey, list[float]] = dict(cached)
        misses = sorted(key for key in non_empty_targets if key not in vectors)
        provider_called = False
        new_vectors: dict[EmbeddingKey, list[float]] = {}

        expected_dimensions: int | None = None
        for cached_vector in vectors.values():
            expected_dimensions = len(cached_vector)
            break
        for start in range(0, len(misses), self._batch_size):
            batch_keys = misses[start : start + self._batch_size]
            batch_texts = [non_empty_targets[key] for key in batch_keys]
            provider_called = True
            try:
                raw_vectors = list(self._embedder(batch_texts))
                if len(raw_vectors) != len(batch_keys):
                    raise ValueError(
                        f"embedding provider returned {len(raw_vectors)} vectors for "
                        f"{len(batch_keys)} inputs"
                    )
                parsed: dict[EmbeddingKey, list[float]] = {}
                for key, raw_vector in zip(batch_keys, raw_vectors, strict=True):
                    parsed_vector = _vector_list(raw_vector)
                    if parsed_vector is None:
                        raise ValueError("embedding provider returned an empty or invalid vector")
                    if expected_dimensions is None:
                        expected_dimensions = len(parsed_vector)
                    elif len(parsed_vector) != expected_dimensions:
                        raise ValueError(
                            "embedding provider returned inconsistent vector dimensions"
                        )
                    parsed[key] = parsed_vector
            except Exception as exc:
                errors.append(f"embedding:{exc}")
                break
            vectors.update(parsed)
            new_vectors.update(parsed)

        if new_vectors:
            self._cache_upsert(new_vectors, content_hashes, resolved_model)
        missing_keys = sorted(set(all_keys) - set(vectors))
        return EmbeddingLookupResult(
            model=resolved_model,
            vectors=vectors,
            cached_keys=frozenset(key for key in cached_keys if key in vectors),
            missing_keys=missing_keys,
            errors=errors,
            provider_called=provider_called,
        )

    def semantic_edges(
        self,
        targets: Sequence[EmbeddingTarget],
        *,
        threshold: float = 0.5,
        max_neighbors: int = 5,
    ) -> tuple[list[SemanticEdge], EmbeddingLookupResult]:
        """Build bounded positive-similarity edges from embedded targets."""
        result = self.embed_targets(targets)
        if max_neighbors <= 0 or len(result.vectors) < 2:
            return [], result
        keys = sorted(result.vectors)
        pairs: list[tuple[float, EmbeddingKey, EmbeddingKey]] = []
        for index, left_key in enumerate(keys):
            for right_key in keys[index + 1 :]:
                score = cosine_similarity(result.vectors[left_key], result.vectors[right_key])
                if score <= 0.0 or score < threshold:
                    continue
                pairs.append((round(score, 6), left_key, right_key))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        neighbor_counts: Counter[EmbeddingKey] = Counter()
        model = result.model or "unavailable"
        edges: list[SemanticEdge] = []
        for score, left_key, right_key in pairs:
            if (
                neighbor_counts[left_key] >= max_neighbors
                or neighbor_counts[right_key] >= max_neighbors
            ):
                continue
            neighbor_counts[left_key] += 1
            neighbor_counts[right_key] += 1
            edges.append(
                SemanticEdge(
                    source_kind=left_key[0],
                    source_id=left_key[1],
                    target_kind=right_key[0],
                    target_id=right_key[1],
                    score=score,
                    model=model,
                )
            )
        return edges, result


def create_embedding_service(
    *,
    settings: LLMSettings,
    engine: Engine | None,
    embedder: EmbeddingFn | None = None,
) -> CachedEmbeddingService | None:
    """Build a cached embedding service when an embedding model is configured."""
    if not settings.embedding_model:
        return None
    resolved_embedder = embedder or EmbeddingClient(settings=settings).embed
    return CachedEmbeddingService(
        embedder=resolved_embedder,
        engine=engine,
        model=settings.embedding_model,
    )
