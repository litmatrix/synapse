"""Default construction of orchestrated pipeline clients."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.engine import Engine

from synapse.clients.embeddings import EmbeddingClient
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.llm import LLMClient
from synapse.clients.pubmed import PubMedClient
from synapse.clients.pubtator3 import PubTator3Client
from synapse.config import Settings
from synapse.db.repositories.cache import ScopedHttpCache
from synapse.pipeline.config import RunConfig


@dataclass(frozen=True)
class PipelineClients:
    pubmed: PubMedClient
    pubtator: PubTator3Client
    europepmc: EuropePMCClient
    llm: LLMClient
    embedding: EmbeddingClient | None = None

    def close(self) -> None:
        self.pubmed.close()
        self.pubtator.close()
        self.europepmc.close()


def build_pipeline_clients(
    settings: Settings,
    engine: Engine,
    config: RunConfig,
) -> PipelineClients:
    """Build source clients with scoped HTTP caching and budgeted LLM settings."""
    cache = ScopedHttpCache(engine)
    embedding = (
        EmbeddingClient(settings=settings.llm) if settings.llm.embedding_model is not None else None
    )
    return PipelineClients(
        pubmed=PubMedClient.from_settings(settings, cache=cache),
        pubtator=PubTator3Client.from_settings(settings, cache=cache),
        europepmc=EuropePMCClient.from_settings(settings, cache=cache),
        llm=LLMClient(
            settings=config.effective_llm_settings(settings.llm),
            engine=engine,
        ),
        embedding=embedding,
    )
