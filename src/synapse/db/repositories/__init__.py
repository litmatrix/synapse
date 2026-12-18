"""Repository classes for database access."""

from synapse.db.repositories.cooccurrence import CooccurrenceRepository
from synapse.db.repositories.entities import EntityRepository
from synapse.db.repositories.mentions import MentionRepository
from synapse.db.repositories.papers import PaperRepository

__all__ = [
    "CooccurrenceRepository",
    "EntityRepository",
    "MentionRepository",
    "PaperRepository",
]
