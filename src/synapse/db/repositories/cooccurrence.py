"""Repository for scope-materialized entity co-occurrence counts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import combinations

from sqlalchemy import delete as sa_delete
from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import EntityCooccurrence, Mention


def canonical_pair(entity_a_id: str, entity_b_id: str) -> tuple[str, str]:
    """Order a pair of entity IDs canonically for storage and lookup."""
    if entity_a_id <= entity_b_id:
        return entity_a_id, entity_b_id
    return entity_b_id, entity_a_id


class CooccurrenceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def rebuild(self, scope_key: str, paper_ids: Sequence[int] | None = None) -> int:
        """Recompute co-occurrence counts for a scope and return the pair count.

        ``paper_ids=None`` uses every cached paper. Passing an explicit paper set
        (an empty set included) restricts the computation to that corpus.
        """
        self.session.execute(
            sa_delete(EntityCooccurrence).where(EntityCooccurrence.scope_key == scope_key)
        )

        stmt = select(Mention.paper_id, Mention.entity_id).order_by(
            Mention.paper_id, Mention.entity_id
        )
        if paper_ids is not None:
            if not paper_ids:
                self.session.flush()
                return 0
            stmt = stmt.where(Mention.paper_id.in_(paper_ids))

        entities_by_paper: dict[int, set[str]] = {}
        for paper_id, entity_id in self.session.execute(stmt).all():
            entities_by_paper.setdefault(paper_id, set()).add(entity_id)

        counts: Counter[tuple[str, str]] = Counter()
        for entities in entities_by_paper.values():
            for entity_a_id, entity_b_id in combinations(sorted(entities), 2):
                counts[(entity_a_id, entity_b_id)] += 1

        now = utcnow()
        rows = [
            EntityCooccurrence(
                scope_key=scope_key,
                entity_a_id=entity_a_id,
                entity_b_id=entity_b_id,
                paper_count=paper_count,
                updated_at=now,
            )
            for (entity_a_id, entity_b_id), paper_count in sorted(counts.items())
        ]
        self.session.add_all(rows)
        self.session.flush()
        return len(rows)

    def lookup(self, scope_key: str, entity_a_id: str, entity_b_id: str) -> int:
        if entity_a_id == entity_b_id:
            return 0
        a_id, b_id = canonical_pair(entity_a_id, entity_b_id)
        stmt = select(EntityCooccurrence.paper_count).where(
            EntityCooccurrence.scope_key == scope_key,
            EntityCooccurrence.entity_a_id == a_id,
            EntityCooccurrence.entity_b_id == b_id,
        )
        count = self.session.scalar(stmt)
        return int(count or 0)

    def top_pairs(self, scope_key: str, limit: int = 20) -> list[EntityCooccurrence]:
        stmt = (
            select(EntityCooccurrence)
            .where(EntityCooccurrence.scope_key == scope_key)
            .order_by(
                EntityCooccurrence.paper_count.desc(),
                EntityCooccurrence.entity_a_id,
                EntityCooccurrence.entity_b_id,
            )
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def papers_for_pair(
        self,
        entity_a_id: str,
        entity_b_id: str,
        paper_ids: Sequence[int] | None = None,
    ) -> list[int]:
        """Return paper IDs mentioning both entities, optionally within a paper set."""
        if entity_a_id == entity_b_id:
            return []
        if paper_ids is not None and not paper_ids:
            return []
        other_papers = select(Mention.paper_id).where(Mention.entity_id == entity_b_id)
        stmt = (
            select(Mention.paper_id)
            .where(
                Mention.entity_id == entity_a_id,
                Mention.paper_id.in_(other_papers),
            )
            .order_by(Mention.paper_id)
        )
        if paper_ids is not None:
            stmt = stmt.where(Mention.paper_id.in_(paper_ids))
        return list(self.session.scalars(stmt))
