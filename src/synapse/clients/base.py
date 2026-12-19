"""Shared HTTP transport with rate limiting, retries, and raw-response caching."""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any

import httpx

from synapse.db.repositories.cache import HttpCacheRepository

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 30.0
MAX_RETRY_AFTER_SECONDS = 60.0


class SourceError(Exception):
    """Base error raised by source API clients."""


class SourceRequestError(SourceError):
    """Non-retryable client error returned by a source API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body_snippet: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body_snippet = body_snippet


class SourceUnavailableError(SourceError):
    """Source API remained unavailable after exhausting retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body_snippet: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body_snippet = body_snippet


class RateLimiter:
    """Thread-safe minimum-interval rate limiter with injectable clock and sleep."""

    def __init__(
        self,
        rate_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self._interval = 1.0 / rate_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_allowed: float | None = None
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            if self._next_allowed is not None and now < self._next_allowed:
                self._sleep(self._next_allowed - now)
                now = self._clock()
            self._next_allowed = now + self._interval


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    content: bytes
    content_type: str | None = None
    from_cache: bool = False

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)


def parse_retry_after(
    value: str | None,
    *,
    now: Callable[[], datetime] | None = None,
) -> float | None:
    """Parse a Retry-After header value (seconds or HTTP date) into seconds."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        return min(max(0.0, seconds), MAX_RETRY_AFTER_SECONDS)

    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    current = now() if now is not None else datetime.now(UTC)
    delta = (parsed - current).total_seconds()
    return min(max(0.0, delta), MAX_RETRY_AFTER_SECONDS)


def _body_snippet(content: bytes, limit: int = 200) -> str:
    return content[:limit].decode("utf-8", errors="replace")


class CachedHttpClient:
    """HTTP GET client with source rate limiting, retries, and raw response caching."""

    def __init__(
        self,
        *,
        source: str,
        base_url: str,
        cache: HttpCacheRepository | None = None,
        rate_limiter: RateLimiter | None = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        default_params: Mapping[str, Any] | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.source = source
        self.base_url = base_url.rstrip("/")
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._default_params = dict(default_params or {})
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "synapse"},
        )
        self._sleep = sleep
        self._rng = rng
        self._now = now or (lambda: datetime.now(UTC))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> CachedHttpClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _full_url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"

    def _merge_params(self, params: Mapping[str, Any] | None) -> dict[str, Any]:
        merged = dict(self._default_params)
        if params:
            merged.update(params)
        return {key: value for key, value in merged.items() if value is not None}

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float:
        parsed = parse_retry_after(retry_after, now=self._now)
        if parsed is not None:
            return parsed
        base = min(self._backoff_base * (2**attempt), MAX_BACKOFF_SECONDS)
        return base * (1.0 + self._rng() * 0.5)

    def get(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        refresh: bool = False,
    ) -> HttpResponse:
        full_url = self._full_url(path)
        merged_params = self._merge_params(params)
        request_params = merged_params or None

        if self._cache is not None and not refresh:
            cached = self._cache.get_response(
                source=self.source,
                method="GET",
                url=full_url,
                params=request_params,
            )
            if cached is not None:
                return HttpResponse(
                    status_code=cached.status_code or 200,
                    content=bytes(cached.body),
                    content_type=cached.content_type,
                    from_cache=True,
                )

        attempt = 0
        while True:
            if self._rate_limiter is not None:
                self._rate_limiter.acquire()
            try:
                response = self._client.get(full_url, params=request_params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self._max_retries:
                    raise SourceUnavailableError(
                        f"{self.source} request failed after {attempt + 1} attempts: {exc}"
                    ) from exc
                self._sleep(self._retry_delay(attempt, None))
                attempt += 1
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                snippet = _body_snippet(response.content)
                if attempt >= self._max_retries:
                    raise SourceUnavailableError(
                        f"{self.source} request failed with HTTP {response.status_code} "
                        f"after {attempt + 1} attempts",
                        status_code=response.status_code,
                        body_snippet=snippet,
                    )
                retry_after = response.headers.get("Retry-After")
                self._sleep(self._retry_delay(attempt, retry_after))
                attempt += 1
                continue

            if response.status_code >= 400:
                raise SourceRequestError(
                    f"{self.source} request failed with HTTP {response.status_code}",
                    status_code=response.status_code,
                    body_snippet=_body_snippet(response.content),
                )

            content_type = response.headers.get("content-type")
            if self._cache is not None:
                self._cache.put_response(
                    source=self.source,
                    method="GET",
                    url=full_url,
                    params=request_params,
                    body=response.content,
                    status_code=response.status_code,
                    content_type=content_type,
                    fetched_at=self._now(),
                    etag=response.headers.get("etag"),
                    last_modified=response.headers.get("last-modified"),
                )
            return HttpResponse(
                status_code=response.status_code,
                content=response.content,
                content_type=content_type,
                from_cache=False,
            )
