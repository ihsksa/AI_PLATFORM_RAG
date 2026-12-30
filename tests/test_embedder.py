"""Unit tests for embedding generation and L2 normalization."""

import numpy as np
import pytest

from app.embedding.embedder import EmbeddingError, embed_texts


class _DummyResponse:
    def __init__(self, payload, status_error=None):
        self._payload = payload
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error:
            raise self._status_error

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_embed_texts_empty_list(monkeypatch):
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("HTTP request should not be made for empty input")

    monkeypatch.setattr("app.embedding.embedder.httpx.post", should_not_be_called)

    vectors = embed_texts([])
    assert vectors.shape == (0, 0)
    assert vectors.dtype == np.float32


def test_embed_texts_dimensions_dtype_and_normalization(monkeypatch):
    raw_vectors = [
        [3.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]

    monkeypatch.setattr(
        "app.embedding.embedder.httpx.post",
        lambda *args, **kwargs: _DummyResponse({"embeddings": raw_vectors}),
    )

    vectors = embed_texts(["hello", "zero"])
    assert vectors.shape == (2, 4)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors[0]), 1.0, atol=1e-6)
    np.testing.assert_allclose(vectors[0], [0.6, 0.8, 0.0, 0.0], atol=1e-6)
    assert np.isfinite(vectors[1]).all()


def test_embed_texts_rejects_mismatched_count_and_non_finite(monkeypatch):
    monkeypatch.setattr(
        "app.embedding.embedder.httpx.post",
        lambda *args, **kwargs: _DummyResponse({"embeddings": [[1.0, 2.0]]}),
    )
    with pytest.raises(EmbeddingError, match="did not match input count"):
        embed_texts(["one", "two"])

    monkeypatch.setattr(
        "app.embedding.embedder.httpx.post",
        lambda *args, **kwargs: _DummyResponse({"embeddings": [[float("nan"), 1.0]]}),
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        embed_texts(["one"])

    monkeypatch.setattr(
        "app.embedding.embedder.httpx.post",
        lambda *args, **kwargs: _DummyResponse(ValueError("bad json")),
    )
    with pytest.raises(EmbeddingError, match="invalid JSON"):
        embed_texts(["one"])
