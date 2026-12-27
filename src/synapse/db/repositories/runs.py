"""Repository for pipeline runs and their paper corpora."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.base import RunPaperSide, RunStatus, utcnow
from synapse.db.models import Run, RunPaper

_ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PENDING: frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}


class RunRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create_run(
        self,
        entity_a_text: str,
        entity_c_text: str,
        *,
        constraints: Mapping[str, Any] | None = None,
        pipeline_version: str = "0.1.0",
        config_snapshot: Mapping[str, Any] | None = None,
        entity_a_id: str | None = None,
        entity_c_id: str | None = None,
        run_id: str | None = None,
        config_hash: str | None = None,
    ) -> Run:
        run = Run(
            id=run_id or str(uuid4()),
            entity_a_text=entity_a_text,
            entity_c_text=entity_c_text,
            entity_a_id=entity_a_id,
            entity_c_id=entity_c_id,
            constraints=dict(constraints or {}),
            config_hash=config_hash,
            status=RunStatus.PENDING,
            pipeline_version=pipeline_version,
            config_snapshot=dict(config_snapshot or {}),
            created_at=utcnow(),
        )
        self.session.add(run)
        self.session.flush()
        return run

    def get(self, run_id: str) -> Run | None:
        return self.session.get(Run, run_id)

    def list_runs(self, limit: int = 50) -> list[Run]:
        stmt = select(Run).order_by(Run.created_at.desc(), Run.id).limit(limit)
        return list(self.session.scalars(stmt))

    def find_by_config_hash(self, config_hash: str) -> list[Run]:
        stmt = (
            select(Run)
            .where(Run.config_hash == config_hash)
            .order_by(Run.created_at.desc(), Run.id.desc())
        )
        return list(self.session.scalars(stmt))

    def reopen_run(self, run_id: str) -> Run:
        """Mark a non-completed run as running again for resume."""
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        if run.status is RunStatus.COMPLETED:
            raise ValueError(f"completed run cannot be reopened: {run_id}")
        now = utcnow()
        run.status = RunStatus.RUNNING
        if run.started_at is None:
            run.started_at = now
        run.finished_at = None
        run.error = None
        self.session.flush()
        return run

    def set_manifest(self, run_id: str, manifest: Mapping[str, Any]) -> Run:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        run.manifest = dict(manifest)
        self.session.flush()
        return run

    def update_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        error: str | None = None,
        at: datetime | None = None,
    ) -> Run:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        if status not in _ALLOWED_TRANSITIONS[run.status]:
            raise ValueError(f"invalid run status transition: {run.status.value} -> {status.value}")

        now = at or utcnow()
        run.status = status
        if status is RunStatus.RUNNING:
            run.started_at = now
        elif status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
            run.finished_at = now
        if error is not None:
            run.error = error
        self.session.flush()
        return run

    def set_audit_bundle(
        self,
        run_id: str,
        *,
        path: str,
        bundle_hash: str,
        schema_version: str,
    ) -> Run:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        run.audit_bundle_path = path
        run.audit_bundle_hash = bundle_hash
        run.audit_bundle_schema_version = schema_version
        self.session.flush()
        return run

    def add_papers(self, run_id: str, paper_ids: Sequence[int], side: RunPaperSide) -> int:
        if self.get(run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        unique_ids = list(dict.fromkeys(paper_ids))
        for paper_id in unique_ids:
            existing = self.session.get(RunPaper, (run_id, paper_id))
            if existing is None:
                self.session.add(RunPaper(run_id=run_id, paper_id=paper_id, side=side))
            else:
                existing.side = side
        self.session.flush()
        return len(unique_ids)

    def get_papers(self, run_id: str, side: RunPaperSide | None = None) -> list[RunPaper]:
        stmt = select(RunPaper).where(RunPaper.run_id == run_id)
        if side is not None:
            stmt = stmt.where(RunPaper.side == side)
        stmt = stmt.order_by(RunPaper.paper_id)
        return list(self.session.scalars(stmt))

    def get_paper_ids(self, run_id: str, side: RunPaperSide | None = None) -> list[int]:
        return [row.paper_id for row in self.get_papers(run_id, side)]
