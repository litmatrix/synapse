"""Repository for generated hypotheses."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import delete as sa_delete
from sqlalchemy import select
from sqlalchemy.orm import Session

from synapse.db.base import NoveltyStatus, utcnow
from synapse.db.models import Hypothesis, Run


class HypothesisRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def save(
        self,
        *,
        run_id: str,
        hypothesis_text: str,
        causal_chain: list[dict[str, Any]],
        model: str,
        prompt_template_version: str,
        pipeline_version: str,
        experimental_protocol: dict[str, Any] | None = None,
        confidence_score: float | None = None,
        novelty_score: float | None = None,
        novelty_status: NoveltyStatus | None = None,
        dossier: dict[str, Any] | None = None,
        hypothesis_id: str | None = None,
    ) -> Hypothesis:
        if self.session.get(Run, run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        hypothesis = Hypothesis(
            id=hypothesis_id or str(uuid4()),
            run_id=run_id,
            hypothesis_text=hypothesis_text,
            causal_chain=causal_chain,
            experimental_protocol=experimental_protocol,
            confidence_score=confidence_score,
            novelty_score=novelty_score,
            novelty_status=novelty_status,
            model=model,
            prompt_template_version=prompt_template_version,
            pipeline_version=pipeline_version,
            dossier=dossier,
            created_at=utcnow(),
        )
        self.session.add(hypothesis)
        self.session.flush()
        return hypothesis

    def save_for_run(
        self,
        *,
        run_id: str,
        hypothesis_text: str,
        causal_chain: list[dict[str, Any]],
        model: str,
        prompt_template_version: str,
        pipeline_version: str,
        experimental_protocol: dict[str, Any] | None = None,
        confidence_score: float | None = None,
        novelty_score: float | None = None,
        novelty_status: NoveltyStatus | None = None,
        dossier: dict[str, Any] | None = None,
    ) -> Hypothesis:
        """Replace any existing hypothesis rows for the run with a new one."""
        if self.session.get(Run, run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        self.session.execute(sa_delete(Hypothesis).where(Hypothesis.run_id == run_id))
        self.session.flush()
        return self.save(
            run_id=run_id,
            hypothesis_text=hypothesis_text,
            causal_chain=causal_chain,
            model=model,
            prompt_template_version=prompt_template_version,
            pipeline_version=pipeline_version,
            experimental_protocol=experimental_protocol,
            confidence_score=confidence_score,
            novelty_score=novelty_score,
            novelty_status=novelty_status,
            dossier=dossier,
        )

    def get(self, hypothesis_id: str) -> Hypothesis | None:
        return self.session.get(Hypothesis, hypothesis_id)

    def update_final_output(
        self,
        hypothesis_id: str,
        *,
        confidence_score: float,
        novelty_score: float,
        novelty_status: NoveltyStatus,
        experimental_protocol: dict[str, Any],
        dossier: dict[str, Any],
    ) -> Hypothesis:
        """Update the verified synthesis row in place with Stage 5 outputs."""
        hypothesis = self.session.get(Hypothesis, hypothesis_id)
        if hypothesis is None:
            raise LookupError(f"hypothesis not found: {hypothesis_id}")
        hypothesis.confidence_score = confidence_score
        hypothesis.novelty_score = novelty_score
        hypothesis.novelty_status = novelty_status
        hypothesis.experimental_protocol = experimental_protocol
        hypothesis.dossier = dossier
        self.session.flush()
        return hypothesis

    def list_for_run(self, run_id: str) -> list[Hypothesis]:
        stmt = (
            select(Hypothesis)
            .where(Hypothesis.run_id == run_id)
            .order_by(Hypothesis.created_at, Hypothesis.id)
        )
        return list(self.session.scalars(stmt))
