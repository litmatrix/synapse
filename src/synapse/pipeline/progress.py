"""Structured progress events emitted by the pipeline runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from synapse.db.base import utcnow

ProgressEventKind = Literal[
    "run_created",
    "run_cached",
    "run_resumed",
    "run_completed",
    "run_failed",
    "run_cancelled",
    "stage_started",
    "stage_completed",
    "stage_skipped",
    "stage_failed",
    "stage_cancelled",
    "message",
]

STAGE_LABELS: dict[str, str] = {
    "retrieval": "Retrieval",
    "entity_extraction": "Entity extraction",
    "claim_extraction": "Claim extraction",
    "bridge_scoring": "Bridge scoring",
    "synthesis": "Grounded synthesis",
    "dossier": "Dossier",
}


@dataclass(frozen=True)
class PipelineProgressEvent:
    """One user-visible progress event from a pipeline run."""

    kind: ProgressEventKind
    message: str
    run_id: str | None = None
    stage: str | None = None
    status: str | None = None
    timestamp: str = field(default_factory=lambda: utcnow().isoformat())
    data: dict[str, Any] = field(default_factory=dict)
