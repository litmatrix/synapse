"""Repository classes for database access."""

from synapse.db.repositories.bridges import BridgeRecord, BridgeRepository
from synapse.db.repositories.cooccurrence import CooccurrenceRepository
from synapse.db.repositories.entities import EntityRepository
from synapse.db.repositories.hypotheses import HypothesisRepository
from synapse.db.repositories.mentions import MentionRepository
from synapse.db.repositories.papers import PaperRepository
from synapse.db.repositories.runs import RunRepository

__all__ = [
    "BridgeRecord",
    "BridgeRepository",
    "CooccurrenceRepository",
    "EntityRepository",
    "HypothesisRepository",
    "MentionRepository",
    "PaperRepository",
    "RunRepository",
]
