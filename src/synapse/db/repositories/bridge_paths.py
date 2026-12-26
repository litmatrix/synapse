"""Repository for run-scoped bridge paths."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import BridgePathRow, Run

if TYPE_CHECKING:
    from synapse.core.bridge_paths import BridgePath, PathKind


class BridgePathRepository:
    """Store and query ranked bridge paths for a run."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_paths(self, run_id: str, paths: Sequence[BridgePath]) -> list[BridgePath]:
        if self.session.get(Run, run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        self.session.execute(delete(BridgePathRow).where(BridgePathRow.run_id == run_id))
        self.session.flush()
        now = utcnow()
        seen: set[str] = set()
        for path in paths:
            if path.path_hash in seen:
                continue
            seen.add(path.path_hash)
            self.session.add(
                BridgePathRow(
                    run_id=run_id,
                    path_hash=path.path_hash,
                    rank=path.rank,
                    path_kind=path.path_kind,
                    score=path.score,
                    hops=path.hops,
                    nodes=list(path.nodes),
                    labels=list(path.labels),
                    community_ids=list(path.community_ids),
                    crosses_communities=path.crosses_communities,
                    score_components=dict(path.score_components),
                    source_anchors=list(path.source_anchors),
                    target_anchors=list(path.target_anchors),
                    steps=[step.model_dump(mode="json") for step in path.steps],
                    supporting_pmids=list(path.supporting_pmids),
                    supporting_documents=list(path.supporting_documents),
                    supporting_claims=list(path.supporting_claims),
                    supporting_evidence=list(path.supporting_evidence),
                    created_at=now,
                )
            )
        self.session.flush()
        return self.get_paths(run_id)

    def get_paths(self, run_id: str, *, limit: int | None = None) -> list[BridgePath]:
        from synapse.core.bridge_paths import BridgePath as BridgePathModel
        from synapse.core.bridge_paths import BridgePathStep as BridgePathStepModel

        stmt = (
            select(BridgePathRow)
            .where(BridgePathRow.run_id == run_id)
            .order_by(BridgePathRow.rank, BridgePathRow.path_hash)
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [
            BridgePathModel(
                path_hash=row.path_hash,
                path_kind=cast("PathKind", row.path_kind),
                rank=row.rank,
                nodes=list(row.nodes or []),
                labels=list(row.labels or []),
                community_ids=list(row.community_ids or []),
                crosses_communities=bool(row.crosses_communities),
                hops=row.hops,
                score=row.score,
                score_components={
                    str(key): float(value) for key, value in (row.score_components or {}).items()
                },
                source_anchors=list(row.source_anchors or []),
                target_anchors=list(row.target_anchors or []),
                steps=[BridgePathStepModel.model_validate(step) for step in (row.steps or [])],
                supporting_pmids=list(row.supporting_pmids or []),
                supporting_documents=list(row.supporting_documents or []),
                supporting_claims=list(row.supporting_claims or []),
                supporting_evidence=list(row.supporting_evidence or []),
            )
            for row in self.session.scalars(stmt)
        ]

    def count_paths(self, run_id: str) -> int:
        total = self.session.scalar(
            select(func.count()).select_from(BridgePathRow).where(BridgePathRow.run_id == run_id)
        )
        return int(total or 0)
