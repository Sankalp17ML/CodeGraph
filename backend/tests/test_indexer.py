"""Tests for Indexer."""
import tempfile
from pathlib import Path

import numpy as np

from app.chunking import ChunkMetadata, ChunkType, CodeChunk
from app.embeddings import SentenceTransformerProvider
from app.indexing import FAISSIndex, Indexer


class TestIndexer:
    """Test Indexer (requires embedding model - may be slow)."""

    def test_index_fixture_repo(self) -> None:
        """Test indexing the fixture repository."""
        provider = SentenceTransformerProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir) / "test_repo"
            repo_root.mkdir()
            (repo_root / "test.py").write_text("def hello(): pass\n")

            indexer = Indexer(
                repo_id="test-repo",
                revision_id="abc123",
                repo_root=repo_root,
                embedding_provider=provider,
                index_path=Path(tmpdir) / "index",
            )

            total_chunks = indexer.index_repository()
            assert total_chunks > 0
            assert indexer.index.ntotal == total_chunks

    def test_search_after_indexing(self) -> None:
        """Test searching after indexing."""
        provider = SentenceTransformerProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir) / "test_repo"
            repo_root.mkdir()
            (repo_root / "test.py").write_text("""
def hello_world():
    \"\"\"Say hello.\"\"\"
    return "hello"

def add_numbers(a: int, b: int) -> int:
    return a + b
""")

            indexer = Indexer(
                repo_id="test-repo",
                revision_id="abc123",
                repo_root=repo_root,
                embedding_provider=provider,
                index_path=Path(tmpdir) / "index",
            )

            indexer.index_repository()
            
            # Search for "hello"
            results = indexer.search("hello", k=5)
            assert len(results) > 0
            assert results[0][1] > 0.3  # Positive semantic similarity on cosine index

    def test_persist_and_reload(self) -> None:
        """Test persisting and reloading index."""
        provider = SentenceTransformerProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir) / "test_repo"
            repo_root.mkdir()
            (repo_root / "test.py").write_text("def test(): pass\n")

            index_path = Path(tmpdir) / "index"
            
            # Create and populate index
            indexer = Indexer(
                repo_id="test-repo",
                revision_id="abc123",
                repo_root=repo_root,
                embedding_provider=provider,
                index_path=index_path,
            )
            indexer.index_repository()
            
            # Load in new indexer
            indexer2 = Indexer(
                repo_id="test-repo",
                revision_id="abc123",
                repo_root=repo_root,
                embedding_provider=provider,
                index_path=index_path,
            )
            
            assert indexer2.index.ntotal == indexer.index.ntotal
            assert indexer2.index.chunk_ids == indexer.index.chunk_ids

    def test_add_chunks(self) -> None:
        """Test adding chunks to existing index."""
        provider = SentenceTransformerProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir) / "test_repo"
            repo_root.mkdir()

            indexer = Indexer(
                repo_id="test-repo",
                revision_id="abc123",
                repo_root=repo_root,
                embedding_provider=provider,
                index_path=Path(tmpdir) / "index",
            )

            # Create test chunks
            chunks = [
                CodeChunk(
                    id="chunk1",
                    content="def hello(): pass",
                    metadata=ChunkMetadata(
                        repository_id="test-repo",
                        revision_id="abc123",
                        file_path="test.py",
                        language="python",
                        symbol_name="hello",
                        symbol_type="function",
                        chunk_type=ChunkType.FUNCTION,
                        line_start=1,
                        line_end=1,
                    ),
                ),
            ]

            indexer.add_chunks(chunks)
            assert indexer.index.ntotal == 1
            assert indexer.index.chunk_ids == ["chunk1"]
