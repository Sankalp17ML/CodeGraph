"""Tests for FAISS index."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from app.indexing import FAISSIndex, IndexMetadataMismatchError


class TestFAISSIndex:
    """Test FAISS index functionality."""

    def test_create_flat_index(self) -> None:
        """Test flat index creation."""
        index = FAISSIndex(dimension=384, index_type="flat")
        assert index.dimension == 384
        assert index.ntotal == 0
        assert index.chunk_ids == []

    def test_add_and_search(self) -> None:
        """Test adding vectors and searching."""
        index = FAISSIndex(dimension=4, index_type="flat")

        # Add some vectors
        embeddings = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float32)
        chunk_ids = ["chunk1", "chunk2", "chunk3"]

        index.add(embeddings, chunk_ids)
        assert index.ntotal == 3
        assert index.chunk_ids == chunk_ids

        # Search for first vector
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        distances, indices, results = index.search(query, k=2)

        assert len(results) == 2
        assert results[0] == "chunk1"  # Should find itself first (highest score)
        assert distances[0][0] > distances[0][1]  # First should have higher score

    def test_save_and_load(self) -> None:
        """Test saving and loading index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "test_index"

            # Create and populate index
            index = FAISSIndex(dimension=4, index_type="flat")
            embeddings = np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ], dtype=np.float32)
            chunk_ids = ["chunk1", "chunk2"]
            index.add(embeddings, chunk_ids)

            # Save
            index.save(index_path)

            # Load
            loaded = FAISSIndex.load(index_path)
            assert loaded.dimension == 4
            assert loaded.ntotal == 2
            assert loaded.chunk_ids == chunk_ids

            # Search on loaded index
            query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            distances, _, results = loaded.search(query, k=1)
            assert results[0] == "chunk1"

    def test_clear(self) -> None:
        """Test clearing index."""
        index = FAISSIndex(dimension=4, index_type="flat")
        embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        index.add(embeddings, ["chunk1"])
        assert index.ntotal == 1
        
        index.clear()
        assert index.ntotal == 0
        assert index.chunk_ids == []

    def test_empty_search(self) -> None:
        """Test searching empty index."""
        index = FAISSIndex(dimension=4, index_type="flat")
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        distances, indices, results = index.search(query, k=5)
        assert len(results) == 0

    def test_dimension_mismatch(self) -> None:
        """Test dimension mismatch error."""
        index = FAISSIndex(dimension=4, index_type="flat")
        embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)  # 3 dims
        try:
            index.add(embeddings, ["chunk1"])
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "dimension" in str(e).lower()

    def test_chunk_id_count_mismatch(self) -> None:
        """Test chunk ID count mismatch error."""
        index = FAISSIndex(dimension=4, index_type="flat")
        embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        try:
            index.add(embeddings, ["chunk1", "chunk2"])  # 2 IDs for 1 vector
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "count" in str(e).lower()

    def test_model_and_dimension_mismatch_on_load(self, tmp_path: Path) -> None:
        index_path = tmp_path / "idx"
        index = FAISSIndex(dimension=4, index_type="flat", model_name="model-a")
        index.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), ["c1"])
        index.save(index_path, extra_metadata={"repository_id": "r1"})

        with pytest.raises(IndexMetadataMismatchError):
            FAISSIndex.load(index_path, expected_dimension=8)

        with pytest.raises(IndexMetadataMismatchError):
            FAISSIndex.load(index_path, expected_dimension=4, expected_model_name="model-b")
