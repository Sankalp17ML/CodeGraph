"""Tests for chunking module."""
from pathlib import Path

from app.chunking import (
    ChunkType,
    CodeChunk,
    chunk_repository,
    generate_chunk_id,
)


class TestChunkModels:
    """Test chunk data models."""

    def test_generate_chunk_id_deterministic(self) -> None:
        """Same input should produce same ID."""
        id1 = generate_chunk_id("def foo(): pass", "test.py", "foo")
        id2 = generate_chunk_id("def foo(): pass", "test.py", "foo")
        assert id1 == id2
        assert len(id1) == 16  # SHA256 truncated to 16 chars

    def test_generate_chunk_id_different_content(self) -> None:
        """Different content should produce different IDs."""
        id1 = generate_chunk_id("def foo(): pass", "test.py", "foo")
        id2 = generate_chunk_id("def bar(): pass", "test.py", "bar")
        assert id1 != id2


class TestChunkRepository:
    """Test full repository chunking."""

    def test_chunk_fixture_repo(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        assert len(chunks) > 0
        assert all(isinstance(c, CodeChunk) for c in chunks)
        assert all(c.id for c in chunks)
        assert all(c.content for c in chunks)
        assert all(c.metadata.repository_id == "test-repo" for c in chunks)
        assert all(c.metadata.revision_id == "abc123" for c in chunks)

    def test_chunk_types_present(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        chunk_types = {c.metadata.chunk_type for c in chunks}
        assert ChunkType.FUNCTION in chunk_types
        assert ChunkType.CLASS in chunk_types
        assert ChunkType.MODULE in chunk_types

    def test_function_chunks_have_metadata(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        func_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.FUNCTION]
        assert len(func_chunks) > 0

        for chunk in func_chunks:
            assert chunk.metadata.symbol_name is not None
            assert chunk.metadata.file_path is not None
            assert chunk.metadata.line_start > 0
            assert chunk.metadata.line_end >= chunk.metadata.line_start
            assert chunk.metadata.language == "python"

    def test_class_chunks_exist(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        class_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.CLASS]
        assert len(class_chunks) >= 3  # User, Token, Settings

        class_names = {c.metadata.symbol_name for c in class_chunks}
        assert class_names == {"User", "Token", "Settings", "Config", "TestAuthModels", "TestAuthHandlers"}

    def test_module_chunk_exists(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        module_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.MODULE]
        assert len(module_chunks) >= 5  # auth.models, auth.handlers, utils.helpers, etc.

        for chunk in module_chunks:
            assert chunk.metadata.symbol_name is not None
            assert "import" in chunk.content.lower() or chunk.metadata.docstring is not None

    def test_parent_child_relationships(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        # Find a class chunk with children
        class_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.CLASS]
        for class_chunk in class_chunks:
            if class_chunk.metadata.child_chunk_ids:
                # Child chunks should exist
                for child_id in class_chunk.metadata.child_chunk_ids:
                    child_chunk = next((c for c in chunks if c.id == child_id), None)
                    assert child_chunk is not None
                    assert child_chunk.metadata.parent_chunk_id == class_chunk.id

    def test_deterministic_chunking(self) -> None:
        """Same repo should produce identical chunks."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks1 = chunk_repository(repo, "test-repo", "abc123")
        chunks2 = chunk_repository(repo, "test-repo", "abc123")

        assert len(chunks1) == len(chunks2)
        sorted1 = sorted(chunks1, key=lambda c: c.id)
        sorted2 = sorted(chunks2, key=lambda c: c.id)
        for c1, c2 in zip(sorted1, sorted2, strict=False):
            assert c1.id == c2.id
            assert c1.content == c2.content
            assert c1.metadata.file_path == c2.metadata.file_path
            assert c1.metadata.symbol_name == c2.metadata.symbol_name

    def test_readme_documentation_chunked(self) -> None:
        """Markdown files should use section-aware documentation chunking."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        chunks = chunk_repository(repo, "test-repo", "abc123")

        doc_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.DOCUMENTATION]
        readme_chunks = [c for c in doc_chunks if "README" in c.metadata.file_path]
        assert len(readme_chunks) > 0
        assert readme_chunks[0].metadata.language == "markdown"

    def test_non_markdown_fallback_chunked(self, tmp_path: Path) -> None:
        """Non-Python, non-markdown files should use fallback chunking."""
        (tmp_path / "settings.toml").write_text("[app]\ndebug = false\n", encoding="utf-8")
        chunks = chunk_repository(tmp_path, "test-repo", "abc123")
        fallback_chunks = [c for c in chunks if c.metadata.chunk_type == ChunkType.FALLBACK]
        assert len(fallback_chunks) == 1
        assert fallback_chunks[0].metadata.language == "toml"
