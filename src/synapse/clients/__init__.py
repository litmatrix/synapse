"""API clients: source clients and the budgeted structured-output LLM client."""

from synapse.clients.base import (
    CachedHttpClient,
    HttpResponse,
    RateLimiter,
    SourceError,
    SourceRequestError,
    SourceUnavailableError,
)
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.llm import (
    LLMBudgetExceededError,
    LLMClient,
    LLMError,
    LLMRequestError,
    LLMResult,
    LLMStructuredOutputError,
    LLMUnavailableError,
)
from synapse.clients.models import (
    CitationRecord,
    EntityMention,
    PubMedArticle,
    PubMedSearchResult,
)
from synapse.clients.pubmed import PubMedClient
from synapse.clients.pubtator3 import PubTator3Client

__all__ = [
    "CachedHttpClient",
    "CitationRecord",
    "EntityMention",
    "EuropePMCClient",
    "HttpResponse",
    "LLMBudgetExceededError",
    "LLMClient",
    "LLMError",
    "LLMRequestError",
    "LLMResult",
    "LLMStructuredOutputError",
    "LLMUnavailableError",
    "PubMedArticle",
    "PubMedClient",
    "PubMedSearchResult",
    "PubTator3Client",
    "RateLimiter",
    "SourceError",
    "SourceRequestError",
    "SourceUnavailableError",
]
