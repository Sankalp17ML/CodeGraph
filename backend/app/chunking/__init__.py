"""Chunking package for CodeGraph."""

from .chunker import Chunker, chunk_repository
from .models import ChunkMetadata, ChunkType, CodeChunk
from .strategies import (
    chunk_class,
    chunk_documentation,
    chunk_fallback,
    chunk_function,
    chunk_module,
    generate_chunk_id,
)

__all__ = [
    "ChunkMetadata",
    "ChunkType",
    "CodeChunk",
    "Chunker",
    "chunk_class",
    "chunk_documentation",
    "chunk_fallback",
    "chunk_function",
    "chunk_module",
    "chunk_repository",
    "generate_chunk_id",
]
