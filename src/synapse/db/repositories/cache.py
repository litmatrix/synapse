"""Repositories for reproducibility caches: raw HTTP responses and LLM calls."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.engine import session_scope
from synapse.db.models import HttpCache, LLMCall

_SECRET_PARAM_NAMES = frozenset(
    {"api_key", "api-key", "apikey", "key", "token", "access_token", "secret", "password"}
)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _strip_secret_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    return {key: value for key, value in params.items() if key.lower() not in _SECRET_PARAM_NAMES}


def canonical_request_key(
    source: str,
    method: str,
    url: str,
    params: Mapping[str, Any] | None = None,
) -> str:
    """Hash a request into a stable cache key, ignoring parameter order and secrets."""
    payload = {
        "source": source,
        "method": method.upper(),
        "url": url,
        "params": _strip_secret_params(params),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_prompt_hash(messages: list[dict[str, Any]]) -> str:
    """Hash prompt messages deterministically for provenance checks."""
    return hashlib.sha256(_canonical_json(messages).encode("utf-8")).hexdigest()


class HttpCacheRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, request_key: str) -> HttpCache | None:
        return self.session.get(HttpCache, request_key)

    def get_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        params: Mapping[str, Any] | None = None,
    ) -> HttpCache | None:
        return self.get(canonical_request_key(source, method, url, params))

    def put(
        self,
        request_key: str,
        *,
        source: str,
        method: str,
        url: str,
        body: bytes | str,
        params: Mapping[str, Any] | None = None,
        status_code: int | None = None,
        content_type: str | None = None,
        fetched_at: datetime | None = None,
        expires_at: datetime | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> HttpCache:
        payload = body.encode("utf-8") if isinstance(body, str) else body
        clean_params = _strip_secret_params(params) or None
        row = self.get(request_key)
        if row is None:
            row = HttpCache(
                request_key=request_key,
                source=source,
                method=method.upper(),
                url=url,
                params=clean_params,
                status_code=status_code,
                content_type=content_type,
                body=payload,
                fetched_at=fetched_at or utcnow(),
                expires_at=expires_at,
                etag=etag,
                last_modified=last_modified,
            )
            self.session.add(row)
        else:
            row.source = source
            row.method = method.upper()
            row.url = url
            row.params = clean_params
            row.status_code = status_code
            row.content_type = content_type
            row.body = payload
            row.fetched_at = fetched_at or utcnow()
            row.expires_at = expires_at
            row.etag = etag
            row.last_modified = last_modified
        self.session.flush()
        return row

    def put_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        body: bytes | str,
        params: Mapping[str, Any] | None = None,
        status_code: int | None = None,
        content_type: str | None = None,
        fetched_at: datetime | None = None,
        expires_at: datetime | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> HttpCache:
        request_key = canonical_request_key(source, method, url, params)
        return self.put(
            request_key,
            source=source,
            method=method,
            url=url,
            body=body,
            params=params,
            status_code=status_code,
            content_type=content_type,
            fetched_at=fetched_at,
            expires_at=expires_at,
            etag=etag,
            last_modified=last_modified,
        )


class HttpCacheStore(Protocol):
    """Storage interface used by the cached HTTP client."""

    def get_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        params: Mapping[str, Any] | None = None,
    ) -> HttpCache | None: ...

    def put_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        body: bytes | str,
        params: Mapping[str, Any] | None = None,
        status_code: int | None = None,
        content_type: str | None = None,
        fetched_at: datetime | None = None,
        expires_at: datetime | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> HttpCache: ...


class ScopedHttpCache:
    """HTTP cache store that commits each read/write in its own short transaction."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def get(self, request_key: str) -> HttpCache | None:
        with session_scope(self._engine) as session:
            return HttpCacheRepository(session).get(request_key)

    def get_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        params: Mapping[str, Any] | None = None,
    ) -> HttpCache | None:
        with session_scope(self._engine) as session:
            return HttpCacheRepository(session).get_response(
                source=source,
                method=method,
                url=url,
                params=params,
            )

    def put_response(
        self,
        *,
        source: str,
        method: str,
        url: str,
        body: bytes | str,
        params: Mapping[str, Any] | None = None,
        status_code: int | None = None,
        content_type: str | None = None,
        fetched_at: datetime | None = None,
        expires_at: datetime | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> HttpCache:
        with session_scope(self._engine) as session:
            return HttpCacheRepository(session).put_response(
                source=source,
                method=method,
                url=url,
                body=body,
                params=params,
                status_code=status_code,
                content_type=content_type,
                fetched_at=fetched_at,
                expires_at=expires_at,
                etag=etag,
                last_modified=last_modified,
            )


class LLMCallRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def record_call(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, Any]],
        prompt_template_version: str | None = None,
        run_id: str | None = None,
        provider: str | None = None,
        response_text: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        latency_ms: int | None = None,
        error: str | None = None,
        prompt_hash: str | None = None,
    ) -> LLMCall:
        call = LLMCall(
            run_id=run_id,
            stage=stage,
            provider=provider,
            model=model,
            prompt_template_version=prompt_template_version,
            prompt_hash=prompt_hash or compute_prompt_hash(messages),
            messages=messages,
            response_text=response_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            error=error,
            created_at=utcnow(),
        )
        self.session.add(call)
        self.session.flush()
        return call

    def list_for_run(self, run_id: str) -> list[LLMCall]:
        stmt = (
            select(LLMCall).where(LLMCall.run_id == run_id).order_by(LLMCall.created_at, LLMCall.id)
        )
        return list(self.session.scalars(stmt))

    def count_for_run(self, run_id: str) -> int:
        total = self.session.scalar(
            select(func.count()).select_from(LLMCall).where(LLMCall.run_id == run_id)
        )
        return int(total or 0)

    def total_tokens(self, run_id: str) -> int:
        input_tokens = self.session.scalar(
            select(func.coalesce(func.sum(LLMCall.input_tokens), 0)).where(LLMCall.run_id == run_id)
        )
        output_tokens = self.session.scalar(
            select(func.coalesce(func.sum(LLMCall.output_tokens), 0)).where(
                LLMCall.run_id == run_id
            )
        )
        return int(input_tokens or 0) + int(output_tokens or 0)

    def total_cost(self, run_id: str) -> float:
        total = self.session.scalar(
            select(func.coalesce(func.sum(LLMCall.cost_usd), 0.0)).where(LLMCall.run_id == run_id)
        )
        return float(total or 0.0)
