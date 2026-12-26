"""Repository classes for database access."""

from synapse.db.repositories.bridge_paths import BridgePathRepository
from synapse.db.repositories.bridges import BridgeRecord, BridgeRepository
from synapse.db.repositories.cache import (
    HttpCacheRepository,
    LLMCallRepository,
    canonical_request_key,
    compute_prompt_hash,
)
from synapse.db.repositories.citations import CitationRepository
from synapse.db.repositories.cooccurrence import CooccurrenceRepository
from synapse.db.repositories.documents import DocumentRepository
from synapse.db.repositories.embeddings import EmbeddingRepository
from synapse.db.repositories.entities import EntityRepository
from synapse.db.repositories.hypotheses import HypothesisRepository
from synapse.db.repositories.library import (
    CollectionRepository,
    NoteRepository,
    SavedPaperRepository,
    TagRepository,
    normalize_tag_name,
)
from synapse.db.repositories.local_corpus import (
    ClaimExtractionCacheRepository,
    IngestionRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
)
from synapse.db.repositories.mentions import MentionRepository
from synapse.db.repositories.papers import PaperRepository
from synapse.db.repositories.runs import RunRepository
from synapse.db.repositories.similar_work import (
    PaperEmbeddingRepository,
    SimilarWorkRepository,
)

__all__ = [
    "BridgePathRepository",
    "BridgeRecord",
    "BridgeRepository",
    "CitationRepository",
    "ClaimExtractionCacheRepository",
    "CollectionRepository",
    "CooccurrenceRepository",
    "DocumentRepository",
    "EmbeddingRepository",
    "EntityRepository",
    "HttpCacheRepository",
    "HypothesisRepository",
    "IngestionRepository",
    "LLMCallRepository",
    "LocalKnowledgeRepository",
    "LocalRunRepository",
    "MentionRepository",
    "NoteRepository",
    "PaperEmbeddingRepository",
    "PaperRepository",
    "RunRepository",
    "SavedPaperRepository",
    "SimilarWorkRepository",
    "TagRepository",
    "canonical_request_key",
    "compute_prompt_hash",
    "normalize_tag_name",
]
