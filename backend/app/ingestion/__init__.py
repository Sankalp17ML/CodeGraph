"""Ingestion package for CodeGraph."""

from .archive import ArchiveExtractionResult, UnsafeArchiveError, safe_extract_zip
from .discovery import discover_files, get_file_count
from .ignore import (
    DEFAULT_IGNORE_PATTERNS,
    get_ignore_patterns,
    read_gitignore,
    should_ignore,
)
from .inventory import (
    RepositoryInventory,
    build_inventory,
    compute_content_fingerprint,
    save_inventory,
)
from .metadata import FileMetadata, extract_metadata, guess_language

__all__ = [
    "ArchiveExtractionResult",
    "DEFAULT_IGNORE_PATTERNS",
    "FileMetadata",
    "RepositoryInventory",
    "UnsafeArchiveError",
    "build_inventory",
    "compute_content_fingerprint",
    "discover_files",
    "extract_metadata",
    "get_file_count",
    "get_ignore_patterns",
    "guess_language",
    "read_gitignore",
    "safe_extract_zip",
    "save_inventory",
    "should_ignore",
]
