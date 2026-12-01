"""Indexer: orchestrates chunking -> embeddings -> FAISS index with metadata."""

import logging
from pathlib import Path

import numpy as np

from ..chunking import CodeChunk, chunk_repository
from ..embeddings import EmbeddingProvider, create_embedding_provider
from ..storage import Storage
from .faiss_index import FAISSIndex

logger = logging.getLogger(__name__)


class Indexer:
    """Orchestrates repository indexing: chunks -> embeddings -> FAISS."""

    def __init__(
        self,
        repo_id: str,
        revision_id: str,
        repo_root: Path,
        embedding_provider: EmbeddingProvider | None = None,
        index_path: Path | None = None,
        index_type: str = "flat",
        max_fallback_lines: int = 100,
        storage: Storage | None = None,
    ):
        self.repo_id = repo_id
        self.revision_id = revision_id
        self.repo_root = repo_root
        self.index_path = index_path
        self.index_type = index_type
        self.max_fallback_lines = max_fallback_lines

        self.embedding_provider = embedding_provider or create_embedding_provider(
            "sentence_transformer"
        )
        self.storage = storage

        if index_path and index_path.with_suffix(".faiss").exists():
            self.index = FAISSIndex.load(
                index_path,
                expected_dimension=self.embedding_provider.dimension,
                expected_model_name=self.embedding_provider.model_name,
            )
            logger.info("Loaded existing index from %s", index_path)
        else:
            self.index = FAISSIndex(
                dimension=self.embedding_provider.dimension,
                index_type=index_type,
                model_name=self.embedding_provider.model_name,
            )

    def index_repository(self) -> int:
        """Index the entire repository cleanly (rebuilding vectors deterministically)."""
        logger.info("Starting indexing for repo=%s, rev=%s", self.repo_id, self.revision_id)

        chunks = chunk_repository(
            self.repo_root,
            self.repo_id,
            self.revision_id,
            self.max_fallback_lines,
        )
        logger.info("Generated %d chunks", len(chunks))

        if not chunks:
            logger.warning("No chunks generated")
            return 0

        # Reset index on full re-index so duplicate vectors do not accumulate
        self.index = FAISSIndex(
            dimension=self.embedding_provider.dimension,
            index_type=self.index_type,
            model_name=self.embedding_provider.model_name,
        )

        texts = [chunk.content for chunk in chunks]
        chunk_ids = [chunk.id for chunk in chunks]

        batch_size = 32
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_embeddings = self.embedding_provider.embed(batch_texts)
            all_embeddings.append(batch_embeddings)

        embeddings = np.vstack(all_embeddings)
        self.index.add(embeddings, chunk_ids)

        if self.storage:
            self.storage.delete_chunks_by_repository(self.repo_id)
            self.storage.save_chunks(chunks)

        if self.index_path:
            self.index.save(
                self.index_path,
                extra_metadata={
                    "repository_id": self.repo_id,
                    "revision_id": self.revision_id,
                    "max_fallback_lines": self.max_fallback_lines,
                },
            )

        return len(chunks)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Search the vector index with a text query."""
        query_embedding = self.embedding_provider.embed_single(query)
        distances, _, chunk_ids = self.index.search(query_embedding, k)

        results: list[tuple[str, float]] = []
        for i, chunk_id in enumerate(chunk_ids):
            if chunk_id and i < len(distances[0]):
                results.append((chunk_id, float(distances[0][i])))
        return results

    def add_chunks(self, chunks: list[CodeChunk]) -> int:
        """Add additional chunks incrementally."""
        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        chunk_ids = [chunk.id for chunk in chunks]
        embeddings = self.embedding_provider.embed(texts)
        self.index.add(embeddings, chunk_ids)

        if self.storage:
            self.storage.save_chunks(chunks)

        if self.index_path:
            self.index.save(
                self.index_path,
                extra_metadata={
                    "repository_id": self.repo_id,
                    "revision_id": self.revision_id,
                },
            )
        return len(chunks)
