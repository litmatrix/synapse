"""Repository for normalized biological entities and aliases."""

from __future__ import annotations

import re
import unicodedata

from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.base import EntityType
from synapse.db.models import Entity, EntityAlias

_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"[\s_]+")


def normalize_alias(text: str) -> str:
    """Normalize an entity alias for case- and punctuation-insensitive lookup."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _PUNCTUATION_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


class EntityRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, entity_id: str) -> Entity | None:
        return self.session.get(Entity, entity_id)

    def upsert(
        self,
        *,
        entity_id: str,
        name: str,
        entity_type: EntityType,
        source_db: str,
    ) -> Entity:
        entity = self.get(entity_id)
        if entity is None:
            entity = Entity(
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                source_db=source_db,
            )
            self.session.add(entity)
        else:
            entity.name = name
            entity.entity_type = entity_type
            entity.source_db = source_db
        self.session.flush()
        return entity

    def add_alias(self, entity_id: str, alias: str, source: str) -> EntityAlias:
        if self.get(entity_id) is None:
            raise LookupError(f"entity not found: {entity_id}")
        normalized = normalize_alias(alias)
        existing = self.session.scalar(
            select(EntityAlias).where(
                EntityAlias.entity_id == entity_id,
                EntityAlias.normalized_alias == normalized,
            )
        )
        if existing is not None:
            return existing
        alias_row = EntityAlias(
            entity_id=entity_id,
            alias=alias,
            normalized_alias=normalized,
            source=source,
        )
        self.session.add(alias_row)
        self.session.flush()
        return alias_row

    def list_aliases(self, entity_id: str) -> list[EntityAlias]:
        stmt = (
            select(EntityAlias)
            .where(EntityAlias.entity_id == entity_id)
            .order_by(EntityAlias.normalized_alias)
        )
        return list(self.session.scalars(stmt))

    def resolve_alias(self, alias: str) -> list[Entity]:
        """Return all entities matching an alias; ambiguous aliases yield multiple hits."""
        normalized = normalize_alias(alias)
        entity_ids = select(EntityAlias.entity_id).where(EntityAlias.normalized_alias == normalized)
        stmt = select(Entity).where(Entity.entity_id.in_(entity_ids)).order_by(Entity.entity_id)
        return list(self.session.scalars(stmt))
