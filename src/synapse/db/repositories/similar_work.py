"""Repositories for Similar Work candidates and paper embedding cache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import PaperEmbedding
from synapse.db.models import SimilarWorkCandidate as SimilarWorkCandidateRow

if TYPE_CHECKING:
    from synapse.core.citation_chase import SideLabel
    from synapse.core.similar_work import (
        SimilarWorkCandidate,
        SimilarWorkMethod,
    )


class SimilarWorkRepository:
    """Store and query run-scoped Similar Work candidate evidence."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_run_candidates(
        self,
        run_id: str,
        candidates: Sequence[SimilarWorkCandidate],
    ) -> None:
        self.session.execute(
            delete(SimilarWorkCandidateRow).where(SimilarWorkCandidateRow.run_id == run_id)
        )
        self.session.flush()
        now = utcnow()
        seen: set[tuple[str | None, str, str]] = set()
        for candidate in candidates:
            key = (candidate.side, candidate.method, candidate.candidate_pmid)
            if key in seen:
                continue
            seen.add(key)
            self.session.add(
                SimilarWorkCandidateRow(
                    run_id=run_id,
                    side=candidate.side,
                    anchor_pmid=candidate.anchor_pmid,
                    anchor_pmids=list(candidate.anchor_pmids),
                    candidate_pmid=candidate.candidate_pmid,
                    method=candidate.method,
                    score=candidate.score,
                    rank=candidate.rank,
                    shared_neighbor_count=candidate.shared_neighbor_count,
                    shared_neighbors=list(candidate.shared_neighbors),
                    component_scores=dict(candidate.component_scores),
                    status=candidate.status,
                    exclusion_reason=candidate.exclusion_reason,
                    details=dict(candidate.details),
                    created_at=now,
                )
            )
        self.session.flush()

    def get_candidates(
        self,
        run_id: str,
        *,
        side: str | None = None,
        method: str | None = None,
        status: str | None = None,
        candidate_pmid: str | None = None,
        limit: int | None = None,
    ) -> list[SimilarWorkCandidate]:
        from synapse.core.similar_work import (
            SimilarWorkCandidate as SimilarWorkCandidateModel,
        )

        stmt = select(SimilarWorkCandidateRow).where(SimilarWorkCandidateRow.run_id == run_id)
        if side is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.side == side)
        if method is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.method == method)
        if status is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.status == status)
        if candidate_pmid is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.candidate_pmid == candidate_pmid)
        stmt = stmt.order_by(
            SimilarWorkCandidateRow.rank,
            SimilarWorkCandidateRow.method,
            SimilarWorkCandidateRow.candidate_pmid,
            SimilarWorkCandidateRow.anchor_pmid,
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [
            SimilarWorkCandidateModel(
                side=cast("SideLabel | None", row.side),
                anchor_pmid=row.anchor_pmid,
                anchor_pmids=list(row.anchor_pmids or []),
                candidate_pmid=row.candidate_pmid,
                method=cast("SimilarWorkMethod", row.method),
                score=row.score,
                rank=row.rank,
                shared_neighbor_count=row.shared_neighbor_count,
                shared_neighbors=list(row.shared_neighbors or []),
                component_scores={
                    str(key): float(value) for key, value in (row.component_scores or {}).items()
                },
                status=row.status,
                exclusion_reason=row.exclusion_reason,
                details=dict(row.details or {}),
            )
            for row in self.session.scalars(stmt)
        ]

    def count_candidates(
        self,
        run_id: str,
        *,
        side: str | None = None,
        method: str | None = None,
        status: str | None = None,
    ) -> int:
        stmt = (
            select(func.count())
            .select_from(SimilarWorkCandidateRow)
            .where(SimilarWorkCandidateRow.run_id == run_id)
        )
        if side is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.side == side)
        if method is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.method == method)
        if status is not None:
            stmt = stmt.where(SimilarWorkCandidateRow.status == status)
        return int(self.session.scalar(stmt) or 0)


class PaperEmbeddingRepository:
    """Cache embedding vectors by paper, model, and content hash."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, paper_id: int, model: str) -> PaperEmbedding | None:
        stmt = select(PaperEmbedding).where(
            PaperEmbedding.paper_id == paper_id,
            PaperEmbedding.model == model,
        )
        return self.session.scalar(stmt)

    def get_many(self, paper_ids: Sequence[int], model: str) -> dict[int, PaperEmbedding]:
        if not paper_ids:
            return {}
        stmt = select(PaperEmbedding).where(
            PaperEmbedding.paper_id.in_(list(paper_ids)),
            PaperEmbedding.model == model,
        )
        return {row.paper_id: row for row in self.session.scalars(stmt)}

    def upsert(
        self,
        *,
        paper_id: int,
        model: str,
        vector: Sequence[float],
        content_hash: str,
    ) -> PaperEmbedding:
        existing = self.get(paper_id, model)
        values = [float(value) for value in vector]
        now = utcnow()
        if existing is None:
            existing = PaperEmbedding(
                paper_id=paper_id,
                model=model,
                dimensions=len(values),
                vector=values,
                content_hash=content_hash,
                created_at=now,
            )
            self.session.add(existing)
        else:
            existing.dimensions = len(values)
            existing.vector = values
            existing.content_hash = content_hash
            existing.created_at = now
        self.session.flush()
        return existing

    def delete(self, paper_id: int, model: str) -> bool:
        existing = self.get(paper_id, model)
        if existing is None:
            return False
        self.session.delete(existing)
        self.session.flush()
        return True
