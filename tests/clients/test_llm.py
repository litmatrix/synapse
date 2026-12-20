"""Tests for the LiteLLM structured-output client."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from litellm.exceptions import (
    AuthenticationError,
    RateLimitError,
    Timeout,
)
from pydantic import BaseModel
from sqlalchemy.engine import Engine

from synapse.clients.llm import (
    LLMBudgetExceededError,
    LLMClient,
    LLMRequestError,
    LLMStructuredOutputError,
    LLMUnavailableError,
)
from synapse.config import LLMSettings
from synapse.db.engine import session_scope
from synapse.db.repositories import LLMCallRepository, RunRepository
from synapse.db.repositories.cache import compute_prompt_hash


class _Answer(BaseModel):
    value: int
    note: str = ""


def _fake_response(
    content: str | None = None,
    *,
    parsed: Any = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    model: str = "gpt-test",
    provider: str | None = "openai",
) -> Any:
    message = SimpleNamespace(content=content, parsed=parsed)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
        model=model,
    )
    if provider is not None:
        response._hidden_params = {"custom_llm_provider": provider}
    return response


class _FakeCompletion:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _llm(
    engine: Engine,
    completion_fn: Callable[..., Any],
    *,
    settings: LLMSettings | None = None,
    fake_clock: Any | None = None,
    cost_fn: Callable[..., Any] | None = None,
    supports_schema_fn: Callable[[str], bool] | None = None,
) -> LLMClient:
    return LLMClient(
        settings=settings or LLMSettings(),
        engine=engine,
        completion_fn=completion_fn,
        cost_fn=cost_fn or (lambda **_: 0.002),
        supports_schema_fn=supports_schema_fn or (lambda _model: True),
        sleep=fake_clock.sleep if fake_clock is not None else (lambda _: None),
        rng=lambda: 0.0,
    )


def _create_run(engine: Engine) -> str:
    with session_scope(engine) as session:
        return RunRepository(session).create_run("fish oil", "raynaud").id


def test_complete_structured_success_and_logs_call(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 7, "note": "ok"}')])
    client = _llm(llm_engine, completion)
    messages = [{"role": "user", "content": "hello"}]

    result = client.complete_structured(
        response_model=_Answer,
        messages=messages,
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output == _Answer(value=7, note="ok")
    assert result.model == "gpt-test"
    assert result.provider == "openai"
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.cost_usd == pytest.approx(0.002)
    assert result.attempts == 1
    assert len(result.call_ids) == 1
    assert result.latency_ms >= 0
    assert len(completion.calls) == 1
    call_kwargs = completion.calls[0]
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["messages"] == messages
    assert call_kwargs["temperature"] == pytest.approx(0.2)
    assert call_kwargs["max_tokens"] == 1500
    assert call_kwargs["timeout"] == pytest.approx(60.0)
    assert call_kwargs["response_format"] is _Answer
    assert call_kwargs["num_retries"] == 0
    assert "api_key" not in call_kwargs
    assert "api_base" not in call_kwargs

    with session_scope(llm_engine) as session:
        calls = LLMCallRepository(session).list_for_run(run_id)
        assert len(calls) == 1
        call = calls[0]
        assert call.stage == "synthesis"
        assert call.prompt_template_version == "synthesis-v1"
        assert call.prompt_hash == compute_prompt_hash(messages)
        assert call.model == "gpt-test"
        assert call.provider == "openai"
        assert call.messages == messages
        assert call.response_text == '{"value": 7, "note": "ok"}'
        assert call.input_tokens == 10
        assert call.output_tokens == 5
        assert call.cost_usd == pytest.approx(0.002)
        assert call.error is None
        assert call.latency_ms >= 0


def test_provider_api_key_and_api_base_are_passed(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 4}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(
            model="gemini/gemini-3.1-flash-lite",
            api_key="gemini-secret",
            api_base="https://generativelanguage.googleapis.com",
        ),
    )

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output.value == 4
    kwargs = completion.calls[0]
    assert kwargs["model"] == "gemini/gemini-3.1-flash-lite"
    assert kwargs["api_key"] == "gemini-secret"
    assert kwargs["api_base"] == "https://generativelanguage.googleapis.com"
    assert "temperature" not in kwargs


def test_gemini_3_plus_models_omit_deprecated_temperature(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    for model in ("gemini/gemini-3.1-flash-lite", "opencode_go/gemini-4-argon"):
        completion = _FakeCompletion([_fake_response('{"value": 5}')])
        client = _llm(llm_engine, completion, settings=LLMSettings(model=model))

        result = client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="synthesis",
            prompt_template_version="synthesis-v1",
        )

        assert result.output.value == 5
        assert completion.calls[0]["model"] == model
        assert "temperature" not in completion.calls[0]


def test_gemini_2_models_keep_configured_temperature(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 6}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(model="gemini/gemini-2.5-flash"),
    )

    client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert completion.calls[0]["temperature"] == pytest.approx(0.2)


def test_complete_structured_uses_override_and_parsed_object(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion(
        [
            _fake_response(
                None,
                parsed=_Answer(value=3, note="parsed"),
                model="other/model",
                provider=None,
            )
        ]
    )
    client = _llm(llm_engine, completion)

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
        model_override="anthropic/claude-sonnet",
        max_output_tokens=111,
    )

    assert result.output == _Answer(value=3, note="parsed")
    assert result.text == ""
    assert result.provider == "other"
    kwargs = completion.calls[0]
    assert kwargs["model"] == "anthropic/claude-sonnet"
    assert kwargs["max_tokens"] == 111
    assert kwargs["response_format"] is _Answer


def test_json_object_fallback_when_schema_unsupported(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 1}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(structured_output_mode="auto"),
        supports_schema_fn=lambda _model: False,
    )

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output == _Answer(value=1)
    assert completion.calls[0]["response_format"] == {"type": "json_object"}

    forced = _llm(
        llm_engine,
        _FakeCompletion([_fake_response('{"value": 2}')]),
        settings=LLMSettings(structured_output_mode="json_schema"),
        supports_schema_fn=lambda _model: False,
    )
    forced_result = forced.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )
    assert forced_result.output.value == 2


def test_retries_rate_limit_with_retry_after_and_logs_attempts(
    llm_engine: Engine, fake_clock: Any
) -> None:
    run_id = _create_run(llm_engine)
    error = RateLimitError("limited", "openai", "gpt-test", headers={"Retry-After": "2"})
    completion = _FakeCompletion([error, _fake_response('{"value": 4}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=2),
        fake_clock=fake_clock,
    )

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output == _Answer(value=4)
    assert result.attempts == 2
    assert len(result.call_ids) == 2
    assert len(completion.calls) == 2
    assert fake_clock.sleeps == [2.0]
    with session_scope(llm_engine) as session:
        calls = LLMCallRepository(session).list_for_run(run_id)
        assert len(calls) == 2
        assert calls[0].error is not None
        assert "RateLimitError" in calls[0].error
        assert calls[0].input_tokens == 0
        assert calls[1].error is None
        assert calls[1].input_tokens == 10


def test_retries_timeout_with_backoff(llm_engine: Engine, fake_clock: Any) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion(
        [Timeout("slow", "gpt-test", "openai"), _fake_response('{"value": 5}')]
    )
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=1, backoff_base_seconds=0.5),
        fake_clock=fake_clock,
    )

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="critic",
        prompt_template_version="critic-v1",
    )

    assert result.output.value == 5
    assert result.attempts == 2
    assert fake_clock.sleeps == [0.5]


def test_non_retryable_error_does_not_retry(llm_engine: Engine, fake_clock: Any) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([AuthenticationError("bad key", "openai", "gpt-test")])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=3),
        fake_clock=fake_clock,
    )

    with pytest.raises(LLMRequestError):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="synthesis",
            prompt_template_version="synthesis-v1",
        )

    assert len(completion.calls) == 1
    assert fake_clock.sleeps == []
    with session_scope(llm_engine) as session:
        calls = LLMCallRepository(session).list_for_run(run_id)
        assert len(calls) == 1
        assert calls[0].error is not None
        assert "AuthenticationError" in calls[0].error


def test_exhausted_retryable_errors_raise_unavailable(llm_engine: Engine, fake_clock: Any) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion(
        [RateLimitError("limited", "openai", "gpt-test") for _ in range(3)]
    )
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=2, backoff_base_seconds=0.5),
        fake_clock=fake_clock,
    )

    with pytest.raises(LLMUnavailableError):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="synthesis",
            prompt_template_version="synthesis-v1",
        )

    assert len(completion.calls) == 3
    assert fake_clock.sleeps == [0.5, 1.0]
    with session_scope(llm_engine) as session:
        assert LLMCallRepository(session).count_for_run(run_id) == 3


def test_invalid_structured_output_retries_then_succeeds(
    llm_engine: Engine, fake_clock: Any
) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response("not json"), _fake_response('{"value": 9}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=1, backoff_base_seconds=0.25),
        fake_clock=fake_clock,
    )

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output.value == 9
    assert result.attempts == 2
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert fake_clock.sleeps == [0.25]
    with session_scope(llm_engine) as session:
        calls = LLMCallRepository(session).list_for_run(run_id)
        assert len(calls) == 2
        assert calls[0].error is not None
        assert "invalid structured output" in calls[0].error
        assert calls[0].response_text == "not json"
        assert calls[0].input_tokens == 10
        assert calls[0].cost_usd == pytest.approx(0.002)
        assert calls[1].error is None


def test_invalid_structured_output_exhausted_raises(llm_engine: Engine, fake_clock: Any) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response("bad"), _fake_response("still bad")])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_retries=1),
        fake_clock=fake_clock,
    )

    with pytest.raises(LLMStructuredOutputError):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="synthesis",
            prompt_template_version="synthesis-v1",
        )

    assert len(completion.calls) == 2
    with session_scope(llm_engine) as session:
        assert LLMCallRepository(session).count_for_run(run_id) == 2


def test_call_budget_checked_before_provider_call(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 1}'), _fake_response('{"value": 2}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_calls=1),
    )

    client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )
    with pytest.raises(LLMBudgetExceededError):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="critic",
            prompt_template_version="critic-v1",
        )

    assert len(completion.calls) == 1


def test_token_budget_checked_before_provider_call(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 1}'), _fake_response('{"value": 2}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_tokens=15),
    )

    client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )
    with pytest.raises(LLMBudgetExceededError):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="critic",
            prompt_template_version="critic-v1",
        )

    assert len(completion.calls) == 1


def test_cost_lookup_failure_records_none(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 1}')])

    def _broken_cost(**_: Any) -> Any:
        raise RuntimeError("no pricing")

    client = _llm(llm_engine, completion, cost_fn=_broken_cost)
    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.cost_usd is None
    with session_scope(llm_engine) as session:
        call = LLMCallRepository(session).list_for_run(run_id)[0]
        assert call.cost_usd is None
        assert call.error is None


def test_no_run_id_logs_call_without_budget_guard(llm_engine: Engine) -> None:
    completion = _FakeCompletion([_fake_response('{"value": 1}')])
    client = _llm(llm_engine, completion, settings=LLMSettings(max_calls=1))

    result = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=None,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )

    assert result.output.value == 1
    with session_scope(llm_engine) as session:
        from sqlalchemy import func, select

        from synapse.db.models import LLMCall

        assert session.scalar(select(func.count()).select_from(LLMCall)) == 1


def test_cost_budget_checked_before_provider_call(llm_engine: Engine) -> None:
    run_id = _create_run(llm_engine)
    completion = _FakeCompletion([_fake_response('{"value": 1}'), _fake_response('{"value": 2}')])
    client = _llm(
        llm_engine,
        completion,
        settings=LLMSettings(max_cost_usd=0.002),
    )

    first = client.complete_structured(
        response_model=_Answer,
        messages=[{"role": "user", "content": "hello"}],
        run_id=run_id,
        stage="synthesis",
        prompt_template_version="synthesis-v1",
    )
    assert first.cost_usd == pytest.approx(0.002)

    with pytest.raises(LLMBudgetExceededError, match="cost budget"):
        client.complete_structured(
            response_model=_Answer,
            messages=[{"role": "user", "content": "hello"}],
            run_id=run_id,
            stage="critic",
            prompt_template_version="critic-v1",
        )

    assert len(completion.calls) == 1
