"""Repository for paper-to-entity mentions."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.base import MentionSource
from synapse.db.models import Entity, Mention, Paper


class MentionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_mention(
        self,
        *,
        paper_id: int,
        entity_id: str,
        source: MentionSource,
        mention_count: int = 1,
        sample_text: str | None = None,
        confidence: float = 1.0,
    ) -> Mention:
        stmt = select(Mention).where(
            Mention.paper_id == paper_id,
            Mention.entity_id == entity_id,
        )
        mention = self.session.scalar(stmt)
        if mention is None:
            mention = Mention(
                paper_id=paper_id,
                entity_id=entity_id,
                mention_count=mention_count,
                sample_text=sample_text,
                source=source,
                confidence=confidence,
            )
            self.session.add(mention)
        else:
            mention.mention_count = mention_count
            mention.sample_text = sample_text
            mention.source = source
            mention.confidence = confidence
        self.session.flush()
        return mention

    def entities_for_paper(self, paper_id: int) -> list[Entity]:
        stmt = (
            select(Entity)
            .join(Mention, Mention.entity_id == Entity.entity_id)
            .where(Mention.paper_id == paper_id)
            .order_by(Entity.entity_id)
        )
        return list(self.session.scalars(stmt))

    def papers_for_entity(self, entity_id: str) -> list[Paper]:
        stmt = (
            select(Paper)
            .join(Mention, Mention.paper_id == Paper.id)
            .where(Mention.entity_id == entity_id)
            .order_by(Paper.id)
        )
        return list(self.session.scalars(stmt))

    def count_for_entity(self, entity_id: str) -> int:
        stmt = select(func.count()).select_from(Mention).where(Mention.entity_id == entity_id)
        total = self.session.scalar(stmt)
        return int(total or 0)
