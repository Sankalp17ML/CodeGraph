"""Embedding provider interface and implementations for CodeGraph."""

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers."""

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        ...

    @property
    def model_name(self) -> str:
        """Return model identifier."""
        ...

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        """Generate L2-normalized embeddings for a list of texts."""
        ...

    def embed_single(self, text: str) -> NDArray[np.float32]:
        """Generate embedding for a single text."""
        ...


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding dimension."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model identifier."""

    @abstractmethod
    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        """Generate embeddings for a list of texts."""

    def embed_single(self, text: str) -> NDArray[np.float32]:
        """Generate embedding for a single text (default: batch of 1)."""
        return np.asarray(self.embed([text])[0], dtype=np.float32)


class HashEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic lightweight CPU hashing embedder for fast offline tests."""

    def __init__(self, dimension: int = 128, model_name: str = "hash-128"):
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower()) or [text.lower()]
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return matrix


def create_embedding_provider(
    provider_type: str = "sentence_transformer",
    **kwargs: Any,
) -> EmbeddingProvider:
    """Factory function to create embedding providers."""
    if provider_type == "sentence_transformer":
        from .sentence_transformers import SentenceTransformerProvider

        return SentenceTransformerProvider(**kwargs)
    if provider_type == "hash":
        return HashEmbeddingProvider(**kwargs)
    raise ValueError(f"Unknown embedding provider: {provider_type}")
