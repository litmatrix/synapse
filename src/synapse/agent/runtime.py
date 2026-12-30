"""Runtime container wiring agent tools to existing Synapse services."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy.engine import Engine

from synapse.agent.audit import AuditLogger
from synapse.agent.auth import Authorizer, Principal
from synapse.agent.errors import AgentError
from synapse.agent.rate_limit import TokenBucketRateLimiter
from synapse.agent.registry import ToolRegistry
from synapse.agent.schemas import AgentResultEnvelopeV1, AgentToolCatalogV1
from synapse.agent.tools import build_tool_specs
from synapse.clients.llm import LLMClient
from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.db.engine import create_db_engine
from synapse.db.migrations import run_migrations
from synapse.pipeline.logging import configure_logging
from synapse.services.audit import AuditService
from synapse.services.dashboard import ClientsFactory, DashboardService
from synapse.services.library import LibraryService
from synapse.services.local_corpus import LocalCorpusService


class AgentRuntime:
    """Own shared engine/services for MCP and local HTTP transports."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        engine: Engine | None = None,
        clients_factory: ClientsFactory | None = None,
        llm: LLMClient | None = None,
        llm_factory: Callable[[Settings, Engine], LLMClient] | None = None,
        embedding_service: Any | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)
        if engine is None:
            ensure_runtime_dirs(self.settings)
            run_migrations(self.settings.db.url)
            self.engine = create_db_engine(self.settings.db.url)
            self._owns_engine = True
        else:
            self.engine = engine
            self._owns_engine = False
        self.clients_factory = clients_factory
        self.llm = llm
        self.llm_factory = llm_factory
        self.embedding_service = embedding_service
        self.authorizer = Authorizer(self.settings.agent_api)
        self.rate_limiter = TokenBucketRateLimiter(
            per_minute=self.settings.agent_api.rate_limit_per_minute,
            burst=self.settings.agent_api.rate_limit_burst,
            clock=clock or time.monotonic,
        )
        self.audit_logger = AuditLogger(
            self.engine,
            enabled=self.settings.agent_api.audit_enabled,
        )
        self._library: LibraryService | None = None
        self._local_corpus: LocalCorpusService | None = None
        self._dashboard: DashboardService | None = None
        self._audit_service: AuditService | None = None
        self.registry = ToolRegistry(self, build_tool_specs())

    @property
    def library(self) -> LibraryService:
        if self._library is None:
            self._library = LibraryService(engine=self.engine)
        return self._library

    @property
    def local_corpus(self) -> LocalCorpusService:
        if self._local_corpus is None:
            self._local_corpus = LocalCorpusService(
                engine=self.engine,
                settings=self.settings,
                llm=self.llm,
                embedding_service=self.embedding_service,
            )
        return self._local_corpus

    @property
    def dashboard(self) -> DashboardService:
        if self._dashboard is None:
            self._dashboard = DashboardService(
                engine=self.engine,
                settings=self.settings,
                clients_factory=self.clients_factory,
            )
        return self._dashboard

    @property
    def audit_service(self) -> AuditService:
        if self._audit_service is None:
            self._audit_service = AuditService(engine=self.engine, settings=self.settings)
        return self._audit_service

    def catalog(self) -> AgentToolCatalogV1:
        return self.registry.catalog()

    def authenticate(self, token: str | None) -> Principal:
        return self.authorizer.authenticate(token)

    def invoke(
        self,
        tool_name: str,
        arguments: Any,
        *,
        token: str | None,
        transport: str = "internal",
        request_id: str | None = None,
    ) -> AgentResultEnvelopeV1:
        return self.registry.invoke(
            tool_name,
            arguments,
            token=token,
            transport=transport,
            request_id=request_id,
        )

    def close(self) -> None:
        if self._owns_engine:
            self.engine.dispose()


def create_agent_runtime(
    settings: Settings | None = None,
    *,
    clients_factory: ClientsFactory | None = None,
    llm: LLMClient | None = None,
    llm_factory: Callable[[Settings, Engine], LLMClient] | None = None,
) -> AgentRuntime:
    return AgentRuntime(
        settings=settings,
        clients_factory=clients_factory,
        llm=llm,
        llm_factory=llm_factory,
    )


def runtime_invoke_mapping(
    runtime: AgentRuntime,
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    token: str | None,
    transport: str,
) -> AgentResultEnvelopeV1:
    if not isinstance(arguments, Mapping):
        raise AgentError("invalid_tool_input", "tool arguments must be a JSON object")
    return runtime.invoke(tool_name, dict(arguments), token=token, transport=transport)
