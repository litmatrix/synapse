"""Repository for ranked bridge candidates of a run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete as sa_delete
from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.models import Run, RunBridge


@dataclass(frozen=True)
class BridgeRecord:
    """Input payload for one ranked bridge candidate."""

    entity_id: str
    rank: int
    score: float
    paper_count_a: int
    paper_count_c: int
    novelty_flag: bool
    details: dict[str, Any] | None = None


class BridgeRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_bridges(self, run_id: str, bridges: Sequence[BridgeRecord]) -> list[RunBridge]:
        """Atomically replace all stored bridges for a run."""
        if self.session.get(Run, run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        self.session.execute(sa_delete(RunBridge).where(RunBridge.run_id == run_id))
        self.session.flush()
        self.session.add_all(
            [
                RunBridge(
                    run_id=run_id,
                    entity_id=bridge.entity_id,
                    rank=bridge.rank,
                    score=bridge.score,
                    paper_count_a=bridge.paper_count_a,
                    paper_count_c=bridge.paper_count_c,
                    novelty_flag=bridge.novelty_flag,
                    details=bridge.details,
                )
                for bridge in bridges
            ]
        )
        self.session.flush()
        return self.list_ranked(run_id)

    def list_ranked(self, run_id: str) -> list[RunBridge]:
        stmt = (
            select(RunBridge)
            .where(RunBridge.run_id == run_id)
            .order_by(RunBridge.rank, RunBridge.entity_id)
        )
        return list(self.session.scalars(stmt))
