"""Tests for the optional LiteLLM embedding client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from synapse.clients.embeddings import EmbeddingClient, EmbeddingError
from synapse.config import LLMSettings


def _response(vectors: list[list[float]]) -> Any:
    return {"data": [{"index": index, "embedding": vector} for index, vector in enumerate(vectors)]}


def test_embedding_client_batches_orders_and_passes_provider_settings() -> None:
    calls: list[dict[str, Any]] = []

    def fake_embedding(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return _response([[0.5, 0.5] for _ in kwargs["input"]])

    client = EmbeddingClient(
        settings=LLMSettings(
            embedding_model="embed-test",
            api_key="test-key",
            api_base="http://embed.local/v1",
            timeout_seconds=5.0,
        ),
        embedding_fn=fake_embedding,
    )

    assert client.model == "embed-test"
    assert client.embed([]) == []
    vectors = client.embed(["a", "b"])
    assert vectors == [[0.5, 0.5], [0.5, 0.5]]
    assert calls[0]["model"] == "embed-test"
    assert calls[0]["input"] == ["a", "b"]
    assert calls[0]["api_key"] == "test-key"
    assert calls[0]["api_base"] == "http://embed.local/v1"
    assert calls[0]["num_retries"] == 0

    ordered = EmbeddingClient(
        settings=LLMSettings(embedding_model="embed-test"),
        embedding_fn=lambda **_: SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.2, 0.8]),
                SimpleNamespace(index=0, embedding=[0.1, 0.9]),
            ]
        ),
    ).embed(["a", "b"])
    assert ordered == [[0.1, 0.9], [0.2, 0.8]]


def test_embedding_client_requires_model_and_retries_failures() -> None:
    with pytest.raises(ValueError, match="embedding_model"):
        EmbeddingClient(settings=LLMSettings())

    attempts = 0
    sleeps: list[float] = []

    def flaky(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise RuntimeError("temporary")
        return _response([[1.0]])

    client = EmbeddingClient(
        settings=LLMSettings(
            embedding_model="embed-test",
            max_retries=2,
            backoff_base_seconds=0.25,
        ),
        embedding_fn=flaky,
        sleep=sleeps.append,
    )
    assert client.embed(["a"]) == [[1.0]]
    assert attempts == 2
    assert sleeps == [0.25]

    always_fail = EmbeddingClient(
        settings=LLMSettings(embedding_model="embed-test", max_retries=0),
        embedding_fn=lambda **_: (_ for _ in ()).throw(RuntimeError("permanent")),
    )
    with pytest.raises(EmbeddingError, match="permanent"):
        always_fail.embed(["a"])


def test_embedding_client_validates_response_shape() -> None:
    def bad_length(**_: Any) -> Any:
        return _response([[1.0], [2.0]])

    with pytest.raises(EmbeddingError, match="returned 2 vectors for 1"):
        EmbeddingClient(
            settings=LLMSettings(embedding_model="embed-test"),
            embedding_fn=bad_length,
        ).embed(["a"])

    def bad_vector(**_: Any) -> Any:
        return {"data": [{"index": 0, "embedding": []}]}

    with pytest.raises(EmbeddingError, match="empty vector"):
        EmbeddingClient(
            settings=LLMSettings(embedding_model="embed-test"),
            embedding_fn=bad_vector,
        ).embed(["a"])

    def inconsistent(**_: Any) -> Any:
        return _response([[1.0], [1.0, 2.0]])

    with pytest.raises(EmbeddingError, match="inconsistent dimensions"):
        EmbeddingClient(
            settings=LLMSettings(embedding_model="embed-test"),
            embedding_fn=inconsistent,
        ).embed(["a", "b"])
