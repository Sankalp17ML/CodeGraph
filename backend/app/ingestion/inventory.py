"""Repository inventory report generation."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .discovery import discover_files
from .ignore import get_ignore_patterns, should_ignore
from .metadata import FileMetadata, extract_metadata


@dataclass
class RepositoryInventory:
    """Complete deterministic inventory of a repository."""

    root_path: str
    total_files: int
    total_size_bytes: int
    total_lines: int
    languages: dict[str, int]  # language -> file count
    files: list[FileMetadata]
    ignored_files_count: int = 0
    ignored_sample: list[str] = field(default_factory=list)
    content_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data["files"] = [asdict(f) for f in self.files]
        return data

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def compute_content_fingerprint(files: list[FileMetadata]) -> str:
    """Compute a deterministic SHA256 fingerprint across sorted file paths and hashes."""
    hasher = hashlib.sha256()
    for meta in sorted(files, key=lambda item: item.path):
        hasher.update(f"{meta.path}:{meta.sha256}\n".encode())
    return hasher.hexdigest()[:16]


def build_inventory(
    root: Path,
    max_file_size: int = 10 * 1024 * 1024,
) -> RepositoryInventory:
    """Build a deterministic inventory of a repository including ignore stats."""
    root = root.resolve()
    files = discover_files(root, max_file_size)

    patterns = get_ignore_patterns(root)
    ignored_paths: list[str] = []
    for path in root.rglob("*"):
        if path.is_file() and should_ignore(path, root, patterns):
            ignored_paths.append(str(path.relative_to(root)))
    ignored_paths.sort()

    metadata_list: list[FileMetadata] = []
    languages: dict[str, int] = {}
    total_size = 0
    total_lines = 0

    for file_path in files:
        meta = extract_metadata(root, file_path)
        metadata_list.append(meta)
        languages[meta.language] = languages.get(meta.language, 0) + 1
        total_size += meta.size_bytes
        total_lines += meta.line_count

    fingerprint = compute_content_fingerprint(metadata_list)

    return RepositoryInventory(
        root_path=str(root),
        total_files=len(metadata_list),
        total_size_bytes=total_size,
        total_lines=total_lines,
        languages=dict(sorted(languages.items())),
        files=metadata_list,
        ignored_files_count=len(ignored_paths),
        ignored_sample=ignored_paths[:50],
        content_fingerprint=fingerprint,
    )


def save_inventory(inventory: RepositoryInventory, output_path: Path) -> None:
    """Save inventory to JSON file."""
    output_path.write_text(inventory.to_json(), encoding="utf-8")
