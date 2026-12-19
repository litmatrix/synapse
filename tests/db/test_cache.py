"""Tests for raw HTTP response caching and LLM call provenance."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.base import RunStatus
from synapse.db.models import HttpCache, LLMCall
from synapse.db.repositories import (
    HttpCacheRepository,
    LLMCallRepository,
    RunRepository,
    canonical_request_key,
    compute_prompt_hash,
)


def test_canonical_request_key_is_stable() -> None:
    first = canonical_request_key(
        "pubmed",
        "get",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"term": "fish oil", "retmax": 20, "nested": {"b": 2, "a": 1}},
    )
    second = canonical_request_key(
        "pubmed",
        "GET",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"nested": {"a": 1, "b": 2}, "retmax": 20, "term": "fish oil"},
    )
    different = canonical_request_key(
        "pubmed",
        "GET",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"term": "magnesium", "retmax": 20},
    )

    assert len(first) == 64
    assert first == second
    assert first != different


def test_canonical_request_key_ignores_secret_params() -> None:
    base = canonical_request_key("pubmed", "GET", "https://example.test", {"term": "fish oil"})
    with_key = canonical_request_key(
        "pubmed",
        "GET",
        "https://example.test",
        {"term": "fish oil", "api_key": "secret-a"},
    )
    different_key = canonical_request_key(
        "pubmed",
        "GET",
        "https://example.test",
        {"term": "fish oil", "API_KEY": "secret-b"},
    )

    assert base == with_key == different_key


def test_http_cache_roundtrip_and_update(http_cache_repo: HttpCacheRepository) -> None:
    key = canonical_request_key("pubmed", "GET", "https://example.test", {"term": "fish oil"})
    fetched = datetime(2024, 1, 2, 3, 4, tzinfo=UTC)
    expires = fetched + timedelta(days=7)
    row = http_cache_repo.put(
        key,
        source="pubmed",
        method="get",
        url="https://example.test",
        body=b"<xml>payload</xml>",
        params={"term": "fish oil"},
        status_code=200,
        content_type="application/xml",
        fetched_at=fetched,
        expires_at=expires,
        etag='"abc"',
        last_modified="Mon, 01 Jan 2024 00:00:00 GMT",
    )

    loaded = http_cache_repo.get(key)
    assert loaded is row
    assert loaded.body == b"<xml>payload</xml>"
    assert loaded.method == "GET"
    assert loaded.fetched_at == fetched
    assert loaded.expires_at == expires
    assert loaded.etag == '"abc"'
    assert loaded.params == {"term": "fish oil"}

    http_cache_repo.put(
        key,
        source="pubmed",
        method="GET",
        url="https://example.test",
        body="updated",
        status_code=500,
    )
    updated = http_cache_repo.get(key)
    assert updated is not None
    assert updated.body == b"updated"
    assert updated.status_code == 500
    assert updated.params is None
    assert http_cache_repo.get("missing") is None


def test_http_cache_response_helpers_strip_secrets(
    session: Session, http_cache_repo: HttpCacheRepository
) -> None:
    row = http_cache_repo.put_response(
        source="pubmed",
        method="GET",
        url="https://example.test/esearch",
        params={"term": "fish oil", "api_key": "top-secret"},
        body='{"ok": true}',
        status_code=200,
        content_type="application/json",
    )

    assert "top-secret" not in str(row.params)
    assert (
        http_cache_repo.get_response(
            source="pubmed",
            method="GET",
            url="https://example.test/esearch",
            params={"term": "fish oil", "api_key": "different"},
        )
        is row
    )
    assert (
        http_cache_repo.get_response(
            source="pubmed",
            method="GET",
            url="https://example.test/esearch",
            params={"term": "magnesium"},
        )
        is None
    )
    total = session.scalar(select(func.count()).select_from(HttpCache))
    assert total == 1


def test_llm_call_provenance_and_cost_totals(
    session: Session,
    llm_call_repo: LLMCallRepository,
    run_repo: RunRepository,
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    messages = [
        {"role": "system", "content": "You are a scientist."},
        {"role": "user", "content": "Build a chain."},
    ]

    first = llm_call_repo.record_call(
        run_id=run.id,
        stage="synthesis",
        provider="openai",
        model="gpt-4o-mini",
        prompt_template_version="synth-v1",
        messages=messages,
        response_text="chain",
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.01,
        latency_ms=1200,
    )
    second = llm_call_repo.record_call(
        run_id=run.id,
        stage="verification",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Check it."}],
        cost_usd=0.02,
        error="timeout",
    )
    third = llm_call_repo.record_call(stage="ad_hoc", model="gpt-4o-mini", messages=[])

    assert first.prompt_hash == compute_prompt_hash(messages)
    assert (
        first.prompt_hash
        == llm_call_repo.record_call(
            stage="other", model="gpt-4o-mini", messages=messages
        ).prompt_hash
    )
    assert first.provider == "openai"
    assert first.input_tokens == 100
    assert first.output_tokens == 50
    assert first.latency_ms == 1200
    assert second.error == "timeout"
    assert third.run_id is None

    calls = llm_call_repo.list_for_run(run.id)
    assert {call.id for call in calls} == {first.id, second.id}
    assert llm_call_repo.total_cost(run.id) == pytest.approx(0.03)
    assert llm_call_repo.total_cost("missing") == 0.0
    assert session.scalar(select(func.count()).select_from(LLMCall)) == 4


def test_deleting_run_nulls_llm_call_run_id(
    session: Session,
    llm_call_repo: LLMCallRepository,
    run_repo: RunRepository,
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    call = llm_call_repo.record_call(
        run_id=run.id,
        stage="synthesis",
        model="gpt-4o-mini",
        messages=[],
        cost_usd=0.05,
    )
    run_repo.update_status(run.id, RunStatus.FAILED, error="stop")

    session.delete(run)
    session.flush()
    session.expire_all()

    loaded = session.get(LLMCall, call.id)
    assert loaded is not None
    assert loaded.run_id is None
    assert loaded.cost_usd == pytest.approx(0.05)


def test_llm_call_count_and_total_tokens_for_run(
    llm_call_repo: LLMCallRepository, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    assert llm_call_repo.count_for_run(run.id) == 0
    assert llm_call_repo.total_tokens(run.id) == 0

    llm_call_repo.record_call(
        run_id=run.id,
        stage="synthesis",
        model="gpt-4o-mini",
        messages=[],
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.01,
    )
    llm_call_repo.record_call(
        run_id=run.id,
        stage="synthesis",
        model="gpt-4o-mini",
        messages=[],
        error="invalid json",
    )
    llm_call_repo.record_call(
        run_id=run.id,
        stage="critic",
        model="gpt-4o-mini",
        messages=[],
        input_tokens=7,
        output_tokens=None,
    )
    llm_call_repo.record_call(
        stage="ad_hoc",
        model="gpt-4o-mini",
        messages=[],
        input_tokens=100,
        output_tokens=100,
    )

    assert llm_call_repo.count_for_run(run.id) == 3
    assert llm_call_repo.total_tokens(run.id) == 22
    assert llm_call_repo.count_for_run("missing") == 0
    assert llm_call_repo.total_tokens("missing") == 0
