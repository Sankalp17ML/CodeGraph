"""File metadata extraction for repository ingestion."""
import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path

# Extension to language mapping
EXTENSION_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".r": "r",
    ".m": "matlab",
    ".jl": "julia",
    ".lua": "lua",
    ".pl": "perl",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".fish": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
    ".xml": "xml",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "ini",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".dockerfile": "dockerfile",
    ".gitignore": "gitignore",
    ".env": "dotenv",
}


@dataclass
class FileMetadata:
    """Metadata for a discovered file."""
    path: str              # Relative path from repo root
    extension: str         # File extension (including dot)
    language: str          # Guessed language
    size_bytes: int        # File size in bytes
    line_count: int        # Number of lines
    sha256: str            # SHA256 hash of content
    mime_type: str | None = None  # MIME type if detectable


def guess_language(path: Path) -> str:
    """Guess programming language from file extension."""
    ext = path.suffix.lower()
    return EXTENSION_LANGUAGE.get(ext, "unknown")


def count_lines(path: Path) -> int:
    """Count lines in a text file."""
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
        return len(content.splitlines())
    except Exception:
        return 0


def compute_sha256(path: Path) -> str:
    """Compute SHA256 hash of file content."""
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
    except Exception:
        pass
    return hasher.hexdigest()


def extract_metadata(root: Path, file_path: Path) -> FileMetadata:
    """Extract metadata for a single file."""
    rel_path = file_path.relative_to(root)
    ext = file_path.suffix.lower()
    language = guess_language(file_path)
    size = file_path.stat().st_size
    lines = count_lines(file_path)
    sha256 = compute_sha256(file_path)
    mime_type, _ = mimetypes.guess_type(str(file_path))

    return FileMetadata(
        path=str(rel_path),
        extension=ext,
        language=language,
        size_bytes=size,
        line_count=lines,
        sha256=sha256,
        mime_type=mime_type,
    )
