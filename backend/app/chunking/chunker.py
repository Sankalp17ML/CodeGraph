"""Main chunker orchestrating all chunking strategies."""

from pathlib import Path

from ..ingestion import discover_files
from ..parsing import ModuleInfo, parse_python_repository
from .models import ChunkType, CodeChunk
from .strategies import (
    chunk_class,
    chunk_documentation,
    chunk_fallback,
    chunk_function,
    chunk_module,
    generate_chunk_id,
)

DOC_EXTENSIONS = {".md", ".rst"}


class Chunker:
    """Orchestrates code-aware and documentation chunking for a repository."""

    def __init__(
        self,
        repo_id: str,
        revision_id: str,
        repo_root: Path,
        max_fallback_lines: int = 100,
    ):
        self.repo_id = repo_id
        self.revision_id = revision_id
        self.repo_root = repo_root.resolve()
        self.max_fallback_lines = max_fallback_lines

    def chunk_repository(self) -> list[CodeChunk]:
        """Chunk entire repository deterministically."""
        all_chunks: list[CodeChunk] = []

        parse_result = parse_python_repository(self.repo_root)
        for module in parse_result.modules:
            all_chunks.extend(self._chunk_module(module))

        python_files = {(self.repo_root / m.file_path).resolve() for m in parse_result.modules}
        all_files = discover_files(self.repo_root)
        for file_path in all_files:
            resolved = file_path.resolve()
            if resolved in python_files:
                continue
            if resolved.suffix.lower() in DOC_EXTENSIONS:
                all_chunks.extend(self._chunk_documentation(resolved))
            else:
                all_chunks.extend(self._chunk_fallback(resolved))

        return all_chunks

    def _chunk_module(self, module: ModuleInfo) -> list[CodeChunk]:
        """Chunk a single Python module."""
        chunks: list[CodeChunk] = []

        function_chunks: list[CodeChunk] = []
        for symbol in module.symbols:
            if symbol.symbol_type in ("function", "method", "async_function", "async_method"):
                chunks.append(chunk_function(symbol, module, self.repo_id, self.revision_id))
                function_chunks.append(chunks[-1])

        class_chunks: list[CodeChunk] = []
        for symbol in module.symbols:
            if symbol.symbol_type == "class":
                method_chunks = [
                    c for c in function_chunks if c.metadata.parent_class == symbol.name
                ]
                class_id = generate_chunk_id(
                    symbol.source_snippet or f"class {symbol.name}:\n    pass",
                    module.file_path,
                    symbol.name,
                )
                for mc in method_chunks:
                    mc.metadata.parent_chunk_id = class_id
                class_chunk = chunk_class(
                    symbol, module, self.repo_id, self.revision_id, method_chunks
                )
                chunks.append(class_chunk)
                class_chunks.append(class_chunk)

        symbol_chunks = [
            c
            for c in chunks
            if c.metadata.chunk_type in (ChunkType.FUNCTION, ChunkType.METHOD, ChunkType.CLASS)
        ]
        module_chunk = chunk_module(module, self.repo_id, self.revision_id, symbol_chunks)
        chunks.append(module_chunk)

        return chunks

    def _chunk_documentation(self, file_path: Path) -> list[CodeChunk]:
        """Section-aware chunking for documentation files."""
        return chunk_documentation(
            file_path,
            self.repo_root,
            self.repo_id,
            self.revision_id,
            self.max_fallback_lines,
        )

    def _chunk_fallback(self, file_path: Path) -> list[CodeChunk]:
        """Fallback chunking for non-Python files."""
        return chunk_fallback(
            file_path,
            self.repo_root,
            self.repo_id,
            self.revision_id,
            self.max_fallback_lines,
        )


def chunk_repository(
    repo_root: Path,
    repo_id: str,
    revision_id: str,
    max_fallback_lines: int = 100,
) -> list[CodeChunk]:
    """Convenience function to chunk a repository."""
    chunker = Chunker(repo_id, revision_id, repo_root, max_fallback_lines)
    return chunker.chunk_repository()
