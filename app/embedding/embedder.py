"""Embedding generation using Ollama's /api/embed endpoint."""

import httpx
import numpy as np

from app.config import EMBED_MODEL, OLLAMA_URL, REQUEST_TIMEOUT


class EmbeddingError(RuntimeError):
    """Raised when the embedding service returns an invalid response."""


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Generate L2-normalized float32 embeddings for a batch of texts.

    Returns a matrix of shape (number_of_texts, embedding_dimensions).
    """
    if not texts:
        return np.empty((0, 0), dtype="float32")

    response = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts,
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as error:
        raise EmbeddingError("Ollama embedding endpoint returned invalid JSON.") from error

    raw_embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
    if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
        raise EmbeddingError("Ollama embedding response did not match input count.")

    vectors = np.array(raw_embeddings, dtype="float32")

    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise EmbeddingError("Ollama returned embeddings with an invalid shape.")

    if not np.isfinite(vectors).all():
        raise EmbeddingError("Ollama returned non-finite embedding values.")

    # L2-normalize vectors so FAISS inner product equals cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    return vectors / norms
