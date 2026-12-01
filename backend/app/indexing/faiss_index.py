"""FAISS vector index with versioned metadata persistence for CodeGraph."""

import json
import logging
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class IndexMetadataMismatchError(ValueError):
    """Raised when loaded index metadata does not match expected model or dimension."""


class FAISSIndex:
    """FAISS index with chunk ID mapping and model/revision metadata."""

    def __init__(
        self,
        dimension: int,
        index_type: str = "flat",
        model_name: str = "unknown",
        normalized: bool = True,
    ):
        self.dimension = dimension
        self.index_type = index_type
        self.model_name = model_name
        self.normalized = normalized
        self._index: faiss.Index | None = None
        self._chunk_ids: list[str] = []
        self.metadata: dict[str, Any] = {}
        self._init_index()

    def _init_index(self) -> None:
        """Initialize the FAISS index based on type."""
        if self.index_type == "flat":
            self._index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "ivf":
            nlist = 100
            quantizer = faiss.IndexFlatIP(self.dimension)
            self._index = faiss.IndexIVFFlat(
                quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
        elif self.index_type == "hnsw":
            self._index = faiss.IndexHNSWFlat(self.dimension, 32)
            self._index.hnsw.efConstruction = 200
            self._index.hnsw.efSearch = 128
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        logger.info("Created %s FAISS index with dimension %d", self.index_type, self.dimension)

    @property
    def index(self) -> faiss.Index:
        assert self._index is not None
        return self._index

    @property
    def chunk_ids(self) -> list[str]:
        return self._chunk_ids

    @property
    def ntotal(self) -> int:
        assert self._index is not None
        return int(self._index.ntotal)

    def add(self, embeddings: NDArray[np.float32], chunk_ids: list[str]) -> None:
        """Add embeddings to the index."""
        assert self._index is not None
        if len(embeddings) != len(chunk_ids):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) != chunk_ids count ({len(chunk_ids)})"
            )
        if len(embeddings) == 0:
            return
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} != index dimension {self.dimension}"
            )

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self.index_type == "ivf" and not self._index.is_trained:
            self._index.train(embeddings)

        self._index.add(embeddings)
        self._chunk_ids.extend(chunk_ids)
        logger.info("Added %d vectors. Total: %d", len(embeddings), self.ntotal)

    def search(
        self,
        query_embedding: NDArray[np.float32],
        k: int = 10,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64], list[str]]:
        """Search for similar vectors."""
        assert self._index is not None
        if self.ntotal == 0:
            return (
                np.array([], dtype=np.float32),
                np.array([], dtype=np.int64),
                [],
            )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise IndexMetadataMismatchError(
                f"Query embedding dimension {query_embedding.shape[1]} "
                f"!= index dimension {self.dimension}"
            )

        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        distances, indices = self._index.search(query_embedding, min(k, self.ntotal))

        chunk_ids: list[str] = []
        for idx in indices[0]:
            if 0 <= idx < len(self._chunk_ids):
                chunk_ids.append(self._chunk_ids[idx])
            else:
                chunk_ids.append("")

        return distances, indices, chunk_ids

    def save(self, path: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        """Save index, chunk IDs, and versioned metadata atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        index_path = path.with_suffix(".faiss")
        ids_path = path.with_suffix(".ids.pkl")
        meta_path = path.with_suffix(".meta.json")

        assert self._index is not None
        faiss.write_index(self._index, str(index_path))

        with open(ids_path, "wb") as f:
            pickle.dump(self._chunk_ids, f)

        meta = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "normalized": self.normalized,
            "chunk_count": len(self._chunk_ids),
            "created_at": datetime.now(UTC).isoformat(),
            **(extra_metadata or {}),
        }
        self.metadata = meta
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: Path,
        expected_dimension: int | None = None,
        expected_model_name: str | None = None,
    ) -> "FAISSIndex":
        """Load index and validate dimension/model metadata if supplied."""
        path = Path(path)
        index_path = path.with_suffix(".faiss")
        ids_path = path.with_suffix(".ids.pkl")
        meta_path = path.with_suffix(".meta.json")

        if not index_path.exists() or not ids_path.exists():
            raise FileNotFoundError(f"Index files not found at {path}")

        index = faiss.read_index(str(index_path))
        with open(ids_path, "rb") as f:
            chunk_ids = pickle.load(f)

        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if expected_dimension is not None and index.d != expected_dimension:
            raise IndexMetadataMismatchError(
                f"Index dimension {index.d} does not match expected {expected_dimension}"
            )
        saved_model = meta.get("model_name")
        if (
            expected_model_name
            and saved_model
            and saved_model != "unknown"
            and saved_model != expected_model_name
        ):
            raise IndexMetadataMismatchError(
                f"Index model {saved_model!r} does not match expected {expected_model_name!r}"
            )

        instance = cls(
            dimension=index.d,
            index_type=str(meta.get("index_type", "flat")),
            model_name=str(saved_model or "unknown"),
            normalized=bool(meta.get("normalized", True)),
        )
        instance._index = index
        instance._chunk_ids = chunk_ids
        instance.metadata = meta
        return instance

    def clear(self) -> None:
        """Clear the index."""
        self._init_index()
        self._chunk_ids = []
