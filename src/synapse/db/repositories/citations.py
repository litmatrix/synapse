"""Repository for persisted citation edges and discovery paths."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import CitationEdge as CitationEdgeRow
from synapse.db.models import DiscoveryPath as DiscoveryPathRow

if TYPE_CHECKING:
    from synapse.core.citation_chase import (
        CitationDirection,
        CitationEdge,
        DiscoveryPath,
        PathKind,
        SideLabel,
    )


class CitationRepository:
    """Store and query run-scoped citation graph edges and paths."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_run_graph(
        self,
        run_id: str,
        edges: Sequence[CitationEdge],
        paths: Sequence[DiscoveryPath],
    ) -> None:
        self.session.execute(delete(DiscoveryPathRow).where(DiscoveryPathRow.run_id == run_id))
        self.session.execute(delete(CitationEdgeRow).where(CitationEdgeRow.run_id == run_id))
        self.session.flush()
        now = utcnow()
        seen_edges: set[tuple[str, str]] = set()
        for edge in edges:
            edge_key = (edge.citing_pmid, edge.cited_pmid)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            self.session.add(
                CitationEdgeRow(
                    run_id=run_id,
                    citing_pmid=edge.citing_pmid,
                    cited_pmid=edge.cited_pmid,
                    discovered_via=edge.discovered_via,
                    queried_pmid=edge.queried_pmid,
                    first_hop=edge.first_hop,
                    first_root_pmid=edge.first_root_pmid,
                    record_metadata=dict(edge.record_metadata),
                    created_at=now,
                )
            )
        seen_paths: set[tuple[str, str | None, str, str, str]] = set()
        for path in paths:
            path_key = (
                path.path_kind,
                path.side,
                path.root_pmid,
                path.target_pmid,
                path.path_hash,
            )
            if path_key in seen_paths:
                continue
            seen_paths.add(path_key)
            self.session.add(
                DiscoveryPathRow(
                    run_id=run_id,
                    path_kind=path.path_kind,
                    side=path.side,
                    root_pmid=path.root_pmid,
                    target_pmid=path.target_pmid,
                    depth=path.depth,
                    nodes=list(path.nodes),
                    steps=[step.model_dump(mode="json") for step in path.steps],
                    path_hash=path.path_hash,
                    created_at=now,
                )
            )
        self.session.flush()

    def get_edges(
        self,
        run_id: str,
        *,
        citing_pmid: str | None = None,
        cited_pmid: str | None = None,
    ) -> list[CitationEdge]:
        from synapse.core.citation_chase import CitationEdge as CitationEdgeModel

        stmt = select(CitationEdgeRow).where(CitationEdgeRow.run_id == run_id)
        if citing_pmid is not None:
            stmt = stmt.where(CitationEdgeRow.citing_pmid == citing_pmid)
        if cited_pmid is not None:
            stmt = stmt.where(CitationEdgeRow.cited_pmid == cited_pmid)
        stmt = stmt.order_by(CitationEdgeRow.citing_pmid, CitationEdgeRow.cited_pmid)
        return [
            CitationEdgeModel(
                citing_pmid=row.citing_pmid,
                cited_pmid=row.cited_pmid,
                discovered_via=cast("CitationDirection", row.discovered_via),
                queried_pmid=row.queried_pmid,
                first_hop=row.first_hop,
                first_root_pmid=row.first_root_pmid,
                record_metadata=dict(row.record_metadata or {}),
            )
            for row in self.session.scalars(stmt)
        ]

    def get_paths(
        self,
        run_id: str,
        *,
        target_pmid: str | None = None,
        root_pmid: str | None = None,
        path_kind: str | None = None,
        side: str | None = None,
        limit: int | None = None,
    ) -> list[DiscoveryPath]:
        from synapse.core.citation_chase import CitationStep
        from synapse.core.citation_chase import DiscoveryPath as DiscoveryPathModel

        stmt = select(DiscoveryPathRow).where(DiscoveryPathRow.run_id == run_id)
        if target_pmid is not None:
            stmt = stmt.where(DiscoveryPathRow.target_pmid == target_pmid)
        if root_pmid is not None:
            stmt = stmt.where(DiscoveryPathRow.root_pmid == root_pmid)
        if path_kind is not None:
            stmt = stmt.where(DiscoveryPathRow.path_kind == path_kind)
        if side is not None:
            stmt = stmt.where(DiscoveryPathRow.side == side)
        stmt = stmt.order_by(
            DiscoveryPathRow.path_kind,
            DiscoveryPathRow.side,
            DiscoveryPathRow.root_pmid,
            DiscoveryPathRow.target_pmid,
            DiscoveryPathRow.depth,
            DiscoveryPathRow.path_hash,
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [
            DiscoveryPathModel(
                path_kind=cast("PathKind", row.path_kind),
                side=cast("SideLabel | None", row.side),
                root_pmid=row.root_pmid,
                target_pmid=row.target_pmid,
                depth=row.depth,
                nodes=list(row.nodes or []),
                steps=[CitationStep.model_validate(step) for step in (row.steps or [])],
                path_hash=row.path_hash,
            )
            for row in self.session.scalars(stmt)
        ]

    def get_cross_side_edges(
        self,
        run_id: str,
        pmids_a: Sequence[str],
        pmids_c: Sequence[str],
    ) -> list[CitationEdge]:
        from synapse.core.citation_chase import CitationEdge as CitationEdgeModel

        set_a = sorted(set(pmids_a))
        set_c = sorted(set(pmids_c))
        if not set_a or not set_c:
            return []
        stmt = (
            select(CitationEdgeRow)
            .where(
                CitationEdgeRow.run_id == run_id,
                or_(
                    CitationEdgeRow.citing_pmid.in_(set_a) & CitationEdgeRow.cited_pmid.in_(set_c),
                    CitationEdgeRow.citing_pmid.in_(set_c) & CitationEdgeRow.cited_pmid.in_(set_a),
                ),
            )
            .order_by(CitationEdgeRow.citing_pmid, CitationEdgeRow.cited_pmid)
        )
        return [
            CitationEdgeModel(
                citing_pmid=row.citing_pmid,
                cited_pmid=row.cited_pmid,
                discovered_via=cast("CitationDirection", row.discovered_via),
                queried_pmid=row.queried_pmid,
                first_hop=row.first_hop,
                first_root_pmid=row.first_root_pmid,
                record_metadata=dict(row.record_metadata or {}),
            )
            for row in self.session.scalars(stmt)
        ]

    def count_edges(self, run_id: str) -> int:
        total = self.session.scalar(
            select(func.count())
            .select_from(CitationEdgeRow)
            .where(CitationEdgeRow.run_id == run_id)
        )
        return int(total or 0)

    def count_paths(self, run_id: str, *, path_kind: str | None = None) -> int:
        stmt = (
            select(func.count())
            .select_from(DiscoveryPathRow)
            .where(DiscoveryPathRow.run_id == run_id)
        )
        if path_kind is not None:
            stmt = stmt.where(DiscoveryPathRow.path_kind == path_kind)
        total = self.session.scalar(stmt)
        return int(total or 0)


def edge_dicts(edges: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert core citation edges into JSON-serializable dictionaries."""
    return [
        edge.model_dump(mode="json") if hasattr(edge, "model_dump") else dict(edge)
        for edge in edges
    ]
