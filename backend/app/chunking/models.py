"""Data models for code chunks."""
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ChunkType(StrEnum):
    """Type of code chunk."""
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    MODULE = "module"
    DOCUMENTATION = "documentation"
    FALLBACK = "fallback"


@dataclass
class ChunkMetadata:
    """Metadata for a chunk."""
    repository_id: str
    revision_id: str
    file_path: str
    language: str
    symbol_name: str | None = None
    symbol_type: str | None = None
    chunk_type: ChunkType = ChunkType.FALLBACK
    line_start: int = 0
    line_end: int = 0
    parent_chunk_id: str | None = None
    parent_class: str | None = None  # For methods: parent class name
    child_chunk_ids: list[str] = field(default_factory=list)
    import_edges: list[str] = field(default_factory=list)
    call_edges: list[str] = field(default_factory=list)
    docstring: str | None = None  # For module/class chunks
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CodeChunk:
    """A semantic chunk of code with metadata."""
    id: str
    content: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "content": self.content,
            "metadata": {
                "repository_id": self.metadata.repository_id,
                "revision_id": self.metadata.revision_id,
                "file_path": self.metadata.file_path,
                "language": self.metadata.language,
                "symbol_name": self.metadata.symbol_name,
                "symbol_type": self.metadata.symbol_type,
                "chunk_type": self.metadata.chunk_type.value,
                "line_start": self.metadata.line_start,
                "line_end": self.metadata.line_end,
                "parent_chunk_id": self.metadata.parent_chunk_id,
                "parent_class": self.metadata.parent_class,
                "child_chunk_ids": self.metadata.child_chunk_ids,
                "import_edges": self.metadata.import_edges,
                "call_edges": self.metadata.call_edges,
                "docstring": self.metadata.docstring,
                "extra": self.metadata.extra,
            },
            "embedding": self.embedding,
        }
