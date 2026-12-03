"""CPU-first embedding providers for CodeGraph."""

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed(self, texts: list[str]) -> NDArray[np.float32]: ...

    def embed_single(self, text: str) -> NDArray[np.float32]: ...


class BaseEmbeddingProvider(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> NDArray[np.float32]: ...

    def embed_single(self, text: str) -> NDArray[np.float32]:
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


class SentenceTransformerProvider(BaseEmbeddingProvider):
    """SentenceTransformers-based embedding provider (CPU-first)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = "cpu",
        normalize: bool = True,
    ):
        self._model_name = model_name
        self._normalize = normalize
        self._model: SentenceTransformer | None = None
        self._device = device
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_model()
        assert self._dimension is not None
        return self._dimension

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            ) from exc
        logger.info("Loading embedding model: %s", self._model_name)
        self._model = SentenceTransformer(self._model_name, device=self._device)
        self._dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        self._ensure_model()
        assert self._model is not None
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_single(self, text: str) -> NDArray[np.float32]:
        self._ensure_model()
        return np.asarray(self.embed([text])[0], dtype=np.float32)


def create_embedding_provider(
    provider_type: str = "sentence_transformer", **kwargs: Any
) -> EmbeddingProvider:
    if provider_type == "sentence_transformer":
        return SentenceTransformerProvider(**kwargs)
    if provider_type == "hash":
        return HashEmbeddingProvider(**kwargs)
    raise ValueError(f"Unknown embedding provider: {provider_type}")
