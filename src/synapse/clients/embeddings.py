"""Optional LiteLLM embedding client for Similar Work reranking."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import litellm

from synapse.config import LLMSettings


class EmbeddingError(Exception):
    """Embedding provider request or response failure."""


class EmbeddingClient:
    """Minimal batch embedding client backed by LiteLLM."""

    def __init__(
        self,
        *,
        settings: LLMSettings,
        embedding_fn: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.embedding_model:
            raise ValueError("embedding client requires llm.embedding_model")
        self._settings = settings
        self._model = settings.embedding_model
        self._embedding_fn = embedding_fn or litellm.embedding
        self._sleep = sleep

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text in order."""
        if not texts:
            return []
        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": list(texts),
            "timeout": self._settings.timeout_seconds,
            "num_retries": 0,
        }
        if self._settings.api_key is not None:
            kwargs["api_key"] = self._settings.api_key.get_secret_value()
        if self._settings.api_base:
            kwargs["api_base"] = self._settings.api_base
        last_error: Exception | None = None
        for attempt in range(self._settings.max_retries + 1):
            try:
                response = self._embedding_fn(**kwargs)
                return self._parse_response(response, expected=len(texts))
            except Exception as exc:
                last_error = exc
                if attempt >= self._settings.max_retries:
                    break
                self._sleep(self._settings.backoff_base_seconds * (2**attempt))
        raise EmbeddingError(str(last_error) if last_error is not None else "embedding failed")

    @staticmethod
    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _parse_response(self, response: Any, *, expected: int) -> list[list[float]]:
        data = self._get(response, "data")
        if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
            raise EmbeddingError("embedding response has no data list")
        indexed: list[tuple[int, list[float]]] = []
        for fallback_index, item in enumerate(data):
            vector = self._get(item, "embedding")
            if vector is None:
                vector = self._get(item, "vector")
            if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
                raise EmbeddingError("embedding item has no numeric vector")
            index = self._get(item, "index", fallback_index)
            try:
                parsed_index = int(index)
                parsed_vector = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise EmbeddingError("embedding response contains invalid values") from exc
            if not parsed_vector:
                raise EmbeddingError("embedding response contains an empty vector")
            indexed.append((parsed_index, parsed_vector))
        indexed.sort(key=lambda item: item[0])
        vectors = [vector for _, vector in indexed]
        if len(vectors) != expected:
            raise EmbeddingError(
                f"embedding response returned {len(vectors)} vectors for {expected} inputs"
            )
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise EmbeddingError("embedding response vectors have inconsistent dimensions")
        return vectors
