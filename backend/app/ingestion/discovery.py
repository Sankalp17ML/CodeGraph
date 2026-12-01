"""File discovery for repository ingestion."""
from pathlib import Path

from .ignore import get_ignore_patterns, should_ignore


def discover_files(
    root: Path,
    max_file_size: int = 10 * 1024 * 1024,  # 10 MB default
    follow_symlinks: bool = False,
) -> list[Path]:
    """
    Discover all files in a repository, applying ignore patterns.

    Args:
        root: Repository root directory
        max_file_size: Skip files larger than this (bytes)
        follow_symlinks: Whether to follow symlinks

    Returns:
        List of file paths relative to root, sorted for determinism
    """
    root = root.resolve()
    patterns = get_ignore_patterns(root)
    files: list[Path] = []

    for path in root.rglob("*"):
        # Skip if not a file
        if not path.is_file():
            continue

        # Skip symlinks unless explicitly allowed
        if path.is_symlink() and not follow_symlinks:
            continue

        # Skip ignored
        if should_ignore(path, root, patterns):
            continue

        # Skip large files
        try:
            if path.stat().st_size > max_file_size:
                continue
        except OSError:
            continue

        files.append(path)

    # Sort for deterministic output
    files.sort(key=lambda p: str(p.relative_to(root)))
    return files


def get_file_count(root: Path, max_file_size: int = 10 * 1024 * 1024) -> int:
    """Quick count of discoverable files."""
    return len(discover_files(root, max_file_size))
