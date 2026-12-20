"""LiteLLM wrapper for structured outputs, retries, budgets, and call provenance."""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import litellm
from litellm import exceptions as litellm_exceptions
from pydantic import BaseModel, ValidationError
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import parse_retry_after
from synapse.config import LLMSettings
from synapse.db.engine import session_scope
from synapse.db.repositories import LLMCallRepository

T = TypeVar("T", bound=BaseModel)

RETRYABLE_EXCEPTIONS = (
    litellm_exceptions.RateLimitError,
    litellm_exceptions.APIConnectionError,
    litellm_exceptions.Timeout,
    litellm_exceptions.InternalServerError,
    litellm_exceptions.ServiceUnavailableError,
)
MAX_BACKOFF_SECONDS = 60.0


class LLMError(Exception):
    """Base error raised by the Synapse LLM client."""


class LLMUnavailableError(LLMError):
    """Provider unavailable after exhausting retries."""


class LLMRequestError(LLMError):
    """Non-retryable or unexpected provider request error."""


class LLMStructuredOutputError(LLMError):
    """Provider returned invalid structured output after all retries."""


class LLMBudgetExceededError(LLMError):
    """Per-run LLM call or token budget has been exhausted."""


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    output: T
    text: str
    model: str
    provider: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: int
    attempts: int
    call_ids: list[int]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


_GEMINI_MAJOR_VERSION_RE = re.compile(r"^gemini-(\d+)(?:[.\-]|$)")


def _omit_temperature_for_model(model: str) -> bool:
    """Gemini 3+ deprecates temperature; leave sampling to provider defaults."""
    model_id = model.rsplit("/", 1)[-1].strip().lower()
    match = _GEMINI_MAJOR_VERSION_RE.match(model_id)
    return match is not None and int(match.group(1)) >= 3


def _extract_content(response: Any) -> tuple[str, Any]:
    choices = _get(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        return "", None
    message = _get(choices[0], "message")
    content = _get(message, "content")
    if content is None:
        content_text = ""
    elif isinstance(content, str):
        content_text = content
    else:
        content_text = json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    return content_text, _get(message, "parsed")


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = _get(response, "usage")
    input_tokens = _get(usage, "prompt_tokens")
    if input_tokens is None:
        input_tokens = _get(usage, "input_tokens", 0)
    output_tokens = _get(usage, "completion_tokens")
    if output_tokens is None:
        output_tokens = _get(usage, "output_tokens", 0)
    return int(input_tokens or 0), int(output_tokens or 0)


def _extract_provider(response: Any, model: str) -> str | None:
    hidden = _get(response, "_hidden_params")
    provider = _get(hidden, "custom_llm_provider") if hidden is not None else None
    if isinstance(provider, str) and provider:
        return provider
    if "/" in model:
        return model.split("/", 1)[0]
    return None


def _default_cost(*, completion_response: Any, model: str) -> float | None:
    try:
        cost = litellm.completion_cost(completion_response=completion_response, model=model)
    except Exception:
        return None
    try:
        value = float(cost)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class LLMClient:
    """Budgeted structured-output LLM client with per-attempt provenance logging."""

    def __init__(
        self,
        *,
        settings: LLMSettings,
        engine: Engine,
        completion_fn: Callable[..., Any] | None = None,
        cost_fn: Callable[..., Any] | None = None,
        supports_schema_fn: Callable[[str], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._completion_fn = completion_fn or litellm.completion
        self._cost_fn = cost_fn or _default_cost
        self._supports_schema_fn = supports_schema_fn or litellm.supports_response_schema
        self._sleep = sleep
        self._rng = rng
        self._cancel_token = cancel_token

    def set_cancel_token(self, cancel_token: CancellationToken | None) -> None:
        """Attach or clear the cancellation token for an orchestrated run."""
        self._cancel_token = cancel_token

    @property
    def critic_model(self) -> str:
        """Model configured for the critic pass (falls back to the main model)."""
        return self._settings.critic_model or self._settings.model

    def _check_budget(self, run_id: str | None) -> None:
        if run_id is None:
            return
        with session_scope(self._engine) as session:
            repo = LLMCallRepository(session)
            call_count = repo.count_for_run(run_id)
            token_count = repo.total_tokens(run_id)
            cost_total = repo.total_cost(run_id)
        if call_count >= self._settings.max_calls:
            raise LLMBudgetExceededError(
                f"LLM call budget exceeded for run {run_id}: "
                f"{call_count} >= {self._settings.max_calls}"
            )
        if token_count >= self._settings.max_tokens:
            raise LLMBudgetExceededError(
                f"LLM token budget exceeded for run {run_id}: "
                f"{token_count} >= {self._settings.max_tokens}"
            )
        if self._settings.max_cost_usd is not None and cost_total >= self._settings.max_cost_usd:
            raise LLMBudgetExceededError(
                f"LLM cost budget exceeded for run {run_id}: "
                f"{cost_total:.6f} >= {self._settings.max_cost_usd:.6f} USD"
            )

    def _retry_delay(self, attempt: int, retry_after: str | None) -> float:
        parsed = parse_retry_after(retry_after)
        if parsed is not None:
            return parsed
        base = min(self._settings.backoff_base_seconds * (2**attempt), MAX_BACKOFF_SECONDS)
        return base * (1.0 + self._rng() * 0.5)

    @staticmethod
    def _retry_after_header(exc: Exception) -> str | None:
        headers = getattr(exc, "headers", None)
        if headers is None:
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None)
        if isinstance(headers, Mapping):
            for key in ("Retry-After", "retry-after"):
                value = headers.get(key)
                if value is not None:
                    return str(value)
        return None

    def _select_response_format(
        self, model: str, response_model: type[T]
    ) -> type[T] | dict[str, str]:
        mode = self._settings.structured_output_mode
        if mode == "json_object":
            return {"type": "json_object"}
        if mode == "json_schema":
            return response_model
        try:
            supported = bool(self._supports_schema_fn(model))
        except Exception:
            supported = False
        if supported:
            return response_model
        return {"type": "json_object"}

    def _calculate_cost(self, response: Any, model: str) -> float | None:
        try:
            cost = self._cost_fn(completion_response=response, model=model)
        except Exception:
            return None
        if cost is None:
            return None
        try:
            value = float(cost)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _record_call(
        self,
        *,
        run_id: str | None,
        stage: str,
        prompt_template_version: str,
        model: str,
        provider: str | None,
        messages: list[dict[str, Any]],
        response_text: str | None,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None,
        latency_ms: int,
        error: str | None,
    ) -> int:
        with session_scope(self._engine) as session:
            call = LLMCallRepository(session).record_call(
                run_id=run_id,
                stage=stage,
                provider=provider,
                model=model,
                prompt_template_version=prompt_template_version,
                messages=messages,
                response_text=response_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                error=error[:2000] if error is not None else None,
            )
            return call.id

    def complete_structured(
        self,
        *,
        response_model: type[T],
        messages: list[dict[str, Any]],
        run_id: str | None,
        stage: str,
        prompt_template_version: str,
        model_override: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResult[T]:
        """Call LiteLLM and validate the response against a Pydantic model."""
        model = model_override or self._settings.model
        output_limit = max_output_tokens or self._settings.max_output_tokens
        response_format = self._select_response_format(model, response_model)
        call_ids: list[int] = []
        attempt = 0

        while True:
            if self._cancel_token is not None:
                self._cancel_token.raise_if_cancelled(stage=stage)
            self._check_budget(run_id)
            started = time.perf_counter()
            response_content = ""
            input_tokens = 0
            output_tokens = 0
            cost_usd: float | None = None
            provider: str | None = None
            response_model_name = model

            try:
                completion_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": output_limit,
                    "timeout": self._settings.timeout_seconds,
                    "response_format": response_format,
                    "num_retries": 0,
                }
                if not _omit_temperature_for_model(model):
                    completion_kwargs["temperature"] = self._settings.temperature
                if self._settings.api_key is not None:
                    completion_kwargs["api_key"] = self._settings.api_key.get_secret_value()
                if self._settings.api_base:
                    completion_kwargs["api_base"] = self._settings.api_base
                response = self._completion_fn(**completion_kwargs)
                latency_ms = int(round((time.perf_counter() - started) * 1000))
                response_model_name = str(_get(response, "model") or model)
                provider = _extract_provider(response, response_model_name)
                input_tokens, output_tokens = _extract_usage(response)
                cost_usd = self._calculate_cost(response, response_model_name)
                response_content, parsed = _extract_content(response)

                output: T | None = None
                parse_error: str | None = None
                try:
                    if isinstance(parsed, response_model):
                        output = parsed
                    elif parsed is not None:
                        output = response_model.model_validate(parsed)
                    else:
                        output = response_model.model_validate_json(response_content)
                except (ValidationError, ValueError, TypeError) as exc:
                    parse_error = f"invalid structured output: {exc}"

                if output is not None:
                    call_id = self._record_call(
                        run_id=run_id,
                        stage=stage,
                        prompt_template_version=prompt_template_version,
                        model=response_model_name,
                        provider=provider,
                        messages=messages,
                        response_text=response_content,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        error=None,
                    )
                    call_ids.append(call_id)
                    return LLMResult(
                        output=output,
                        text=response_content,
                        model=response_model_name,
                        provider=provider,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        attempts=attempt + 1,
                        call_ids=call_ids,
                    )

                call_id = self._record_call(
                    run_id=run_id,
                    stage=stage,
                    prompt_template_version=prompt_template_version,
                    model=response_model_name,
                    provider=provider,
                    messages=messages,
                    response_text=response_content,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    error=parse_error,
                )
                call_ids.append(call_id)
                if attempt >= self._settings.max_retries:
                    raise LLMStructuredOutputError(f"{stage}: {parse_error}")
                self._sleep(self._retry_delay(attempt, None))
                attempt += 1
                continue

            except PipelineCancelledError:
                raise
            except LLMStructuredOutputError:
                raise
            except Exception as exc:
                latency_ms = int(round((time.perf_counter() - started) * 1000))
                is_retryable = isinstance(exc, RETRYABLE_EXCEPTIONS)
                error_message = f"{type(exc).__name__}: {exc}"
                call_id = self._record_call(
                    run_id=run_id,
                    stage=stage,
                    prompt_template_version=prompt_template_version,
                    model=model,
                    provider=provider,
                    messages=messages,
                    response_text=None,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=None,
                    latency_ms=latency_ms,
                    error=error_message,
                )
                call_ids.append(call_id)
                if is_retryable and attempt < self._settings.max_retries:
                    retry_after = self._retry_after_header(exc)
                    self._sleep(self._retry_delay(attempt, retry_after))
                    attempt += 1
                    continue
                if is_retryable:
                    raise LLMUnavailableError(f"{stage}: {exc}") from exc
                raise LLMRequestError(f"{stage}: {error_message}") from exc
