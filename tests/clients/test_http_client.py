"""Tests for the cached HTTP client: caching, retries, and errors."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import func, select

from synapse.clients.base import (
    CachedHttpClient,
    SourceRequestError,
    SourceUnavailableError,
    parse_retry_after,
)
from synapse.db.models import HttpCache
from synapse.db.repositories import HttpCacheRepository
from synapse.db.repositories.cache import ScopedHttpCache

BASE_URL = "https://api.test"


def test_get_parses_json_and_caches_raw_response(cache_repo: HttpCacheRepository) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/items").mock(
            return_value=httpx.Response(
                200,
                content=b'{"ok": true}',
                headers={"content-type": "application/json"},
            )
        )
        http = CachedHttpClient(source="test", base_url=BASE_URL, cache=cache_repo)

        first = http.get("/items", params={"b": 2, "a": 1})

        assert first.status_code == 200
        assert first.json() == {"ok": True}
        assert first.from_cache is False
        assert route.call_count == 1

        row = cache_repo.get_response(
            source="test",
            method="GET",
            url=f"{BASE_URL}/items",
            params={"a": 1, "b": 2},
        )
        assert row is not None
        assert row.body == b'{"ok": true}'
        assert row.status_code == 200
        assert row.content_type == "application/json"
        assert row.params == {"a": 1, "b": 2}

        second_http = CachedHttpClient(source="test", base_url=BASE_URL, cache=cache_repo)
        second = second_http.get("/items", params={"a": 1, "b": 2})
        assert second.from_cache is True
        assert second.content == first.content
        assert route.call_count == 1

        refreshed = second_http.get("/items", params={"a": 1, "b": 2}, refresh=True)
        assert refreshed.from_cache is False
        assert route.call_count == 2


def test_secret_params_excluded_from_cache_key_and_storage(
    cache_repo: HttpCacheRepository,
) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/items").mock(return_value=httpx.Response(200, content=b"ok"))
        http = CachedHttpClient(source="test", base_url=BASE_URL, cache=cache_repo)

        first = http.get("/items", params={"q": "fish", "api_key": "secret-a"})
        second = http.get("/items", params={"q": "fish", "api_key": "secret-b"})

        assert first.from_cache is False
        assert second.from_cache is True
        assert route.call_count == 1

    row = cache_repo.get_response(
        source="test",
        method="GET",
        url=f"{BASE_URL}/items",
        params={"q": "fish"},
    )
    assert row is not None
    assert "secret" not in str(row.params)


def test_non_retryable_4xx_raises_and_is_not_cached(
    db_session: Any, cache_repo: HttpCacheRepository
) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/missing").mock(
            return_value=httpx.Response(404, content=b"not found")
        )
        http = CachedHttpClient(source="test", base_url=BASE_URL, cache=cache_repo)

        with pytest.raises(SourceRequestError) as exc_info:
            http.get("/missing")
        assert exc_info.value.status_code == 404
        assert exc_info.value.body_snippet == "not found"

        with pytest.raises(SourceRequestError):
            http.get("/missing")

        assert route.call_count == 2

    total = db_session.scalar(select(func.count()).select_from(HttpCache))
    assert total == 0


def test_retries_transient_statuses_and_respects_retry_after(
    cache_repo: HttpCacheRepository, fake_clock: Any
) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/flaky").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "2"}),
                httpx.Response(503),
                httpx.Response(200, content=b"ok"),
            ]
        )
        http = CachedHttpClient(
            source="test",
            base_url=BASE_URL,
            cache=cache_repo,
            max_retries=4,
            backoff_base=0.5,
            sleep=fake_clock.sleep,
            rng=lambda: 0.0,
        )

        result = http.get("/flaky")

        assert result.content == b"ok"
        assert route.call_count == 3
        assert fake_clock.sleeps == [2.0, 1.0]


def test_retries_timeouts(fake_clock: Any) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/slow").mock(
            side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, content=b"ok")]
        )
        http = CachedHttpClient(
            source="test",
            base_url=BASE_URL,
            max_retries=2,
            backoff_base=0.5,
            sleep=fake_clock.sleep,
            rng=lambda: 0.0,
        )

        result = http.get("/slow")

        assert result.content == b"ok"
        assert route.call_count == 2
        assert fake_clock.sleeps == [0.5]


def test_exhausted_retries_raise_unavailable(fake_clock: Any) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/down").mock(
            return_value=httpx.Response(503, content=b"service down")
        )
        http = CachedHttpClient(
            source="test",
            base_url=BASE_URL,
            max_retries=2,
            backoff_base=0.5,
            sleep=fake_clock.sleep,
            rng=lambda: 0.0,
        )

        with pytest.raises(SourceUnavailableError) as exc_info:
            http.get("/down")

        assert exc_info.value.status_code == 503
        assert exc_info.value.body_snippet == "service down"
        assert route.call_count == 3
        assert fake_clock.sleeps == [0.5, 1.0]


def test_exhausted_timeout_retries_raise_unavailable(fake_clock: Any) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/slow").mock(side_effect=httpx.ReadTimeout("slow"))
        http = CachedHttpClient(
            source="test",
            base_url=BASE_URL,
            max_retries=1,
            backoff_base=0.5,
            sleep=fake_clock.sleep,
            rng=lambda: 0.0,
        )

        with pytest.raises(SourceUnavailableError):
            http.get("/slow")

        assert route.call_count == 2


def test_parse_retry_after() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)

    assert parse_retry_after("2") == 2.0
    assert parse_retry_after("-5") == 0.0
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after(None) is None
    assert parse_retry_after("Thu, 01 Jan 2026 00:00:10 GMT", now=lambda: now) == 10.0
    assert parse_retry_after("Thu, 01 Jan 2025 00:00:00 GMT", now=lambda: now) == 0.0


def test_scoped_http_cache_commits_each_operation_without_lock(
    llm_engine: Any,
) -> None:
    from sqlalchemy.engine import Engine

    from synapse.db.engine import session_scope
    from synapse.db.repositories import RunRepository

    assert isinstance(llm_engine, Engine)
    scoped = ScopedHttpCache(llm_engine)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/scoped").mock(
            return_value=httpx.Response(200, content=b'{"ok": true}')
        )
        http = CachedHttpClient(source="test", base_url=BASE_URL, cache=scoped)
        first = http.get("/scoped", params={"q": "fish"})
        assert first.from_cache is False
        assert route.call_count == 1

        # The response is already committed and visible to a fresh session.
        with session_scope(llm_engine) as session:
            assert session.scalar(select(func.count()).select_from(HttpCache)) == 1
            # A stage-style write in another transaction must not hit a cache lock.
            run = RunRepository(session).create_run("fish oil", "raynaud")
            assert run.id

        second_http = CachedHttpClient(
            source="test", base_url=BASE_URL, cache=ScopedHttpCache(llm_engine)
        )
        second = second_http.get("/scoped", params={"q": "fish"})
        assert second.from_cache is True
        assert second.content == first.content
        assert route.call_count == 1
