"""Local bearer-token authentication and explicit scope checks."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from synapse.agent.errors import AgentError
from synapse.config import AgentApiSettings, AgentScope


@dataclass(frozen=True)
class Principal:
    name: str
    fingerprint: str
    scopes: frozenset[AgentScope]


class Authorizer:
    """Verify one configured local token and its configured scopes."""

    def __init__(self, settings: AgentApiSettings) -> None:
        self._settings = settings

    def configured_token(self) -> str:
        token = self._settings.auth_token
        if token is None or not token.get_secret_value().strip():
            raise AgentError(
                "auth_required",
                "agent API auth token is not configured; set SYNAPSE_AGENT_API__AUTH_TOKEN",
            )
        return token.get_secret_value()

    def authenticate(self, token: str | None) -> Principal:
        expected = self.configured_token()
        if token is None or not token.strip():
            raise AgentError("auth_required", "bearer token is required")
        if not hmac.compare_digest(token.strip(), expected):
            raise AgentError("invalid_token", "bearer token is invalid")
        fingerprint = hashlib.sha256(expected.encode("utf-8")).hexdigest()[:32]
        return Principal(
            name="local",
            fingerprint=fingerprint,
            scopes=frozenset(self._settings.scopes),
        )

    def authorize(self, principal: Principal, required_scope: AgentScope) -> None:
        if required_scope not in principal.scopes:
            raise AgentError(
                "insufficient_scope",
                f"token lacks required scope: {required_scope}",
                details={"required_scope": required_scope},
            )
