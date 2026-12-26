"""Repository for generic cached text embeddings."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import TextEmbedding


class EmbeddingRepository:
    """Store and query text embeddings by target kind/id, model, and content hash."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, target_kind: str, target_id: str, model: str) -> TextEmbedding | None:
        stmt = select(TextEmbedding).where(
            TextEmbedding.target_kind == target_kind,
            TextEmbedding.target_id == target_id,
            TextEmbedding.model == model,
        )
        return self.session.scalar(stmt)

    def get_many(
        self,
        target_kind: str,
        target_ids: Sequence[str],
        model: str,
    ) -> dict[str, TextEmbedding]:
        unique_ids = list(dict.fromkeys(target_id for target_id in target_ids if target_id))
        if not unique_ids:
            return {}
        stmt = select(TextEmbedding).where(
            TextEmbedding.target_kind == target_kind,
            TextEmbedding.target_id.in_(unique_ids),
            TextEmbedding.model == model,
        )
        return {row.target_id: row for row in self.session.scalars(stmt)}

    def upsert(
        self,
        *,
        target_kind: str,
        target_id: str,
        model: str,
        vector: Sequence[float],
        content_hash: str,
    ) -> TextEmbedding:
        existing = self.get(target_kind, target_id, model)
        values = [float(value) for value in vector]
        now = utcnow()
        if existing is None:
            existing = TextEmbedding(
                target_kind=target_kind,
                target_id=target_id,
                model=model,
                content_hash=content_hash,
                dimensions=len(values),
                vector=values,
                created_at=now,
            )
            self.session.add(existing)
        else:
            existing.content_hash = content_hash
            existing.dimensions = len(values)
            existing.vector = values
            existing.created_at = now
        self.session.flush()
        return existing

    def delete(self, target_kind: str, target_id: str, model: str) -> bool:
        existing = self.get(target_kind, target_id, model)
        if existing is None:
            return False
        self.session.delete(existing)
        self.session.flush()
        return True
