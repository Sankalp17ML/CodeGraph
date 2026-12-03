"""Repository and ZIP ingestion: ignore rules, file discovery, metadata, and archive guards."""

import fnmatch
import hashlib
import json
import mimetypes
import shutil
import stat
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_IGNORE_PATTERNS: list[str] = [
    ".git", ".git/**", ".svn", ".hg",
    "__pycache__", "__pycache__/**", "*.pyc", "*.pyo", "*.pyd",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".coverage", "htmlcov",
    "*.egg-info", "dist", "build",
    ".venv", "venv", "env", ".env", "env/**", ".venv/**", "venv/**",
    ".vscode", ".idea", "*.swp", "*.swo", "*~", ".DS_Store", "Thumbs.db",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.crt", "*.cer", "*.p7b", "*.p7c",
    ".env*", "secrets*", "credentials*",
    "*.zip", "*.tar", "*.gz", "*.tgz", "*.rar", "*.7z",
    "node_modules", "node_modules/**", "*.log", "npm-debug.log*",
    "data/**", "*.db", "*.faiss", "*.pkl",
]

EXTENSION_LANGUAGE: dict[str, str] = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".c": "c", ".h": "c", ".hpp": "cpp",
    ".cs": "csharp", ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php",
    ".swift": "swift", ".kt": "kotlin", ".scala": "scala", ".r": "r", ".m": "matlab",
    ".jl": "julia", ".lua": "lua", ".pl": "perl",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".fish": "shell", ".ps1": "powershell",
    ".sql": "sql", ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss",
    ".sass": "sass", ".less": "less", ".xml": "xml", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".conf": "ini", ".md": "markdown", ".rst": "rst", ".txt": "text",
    ".dockerfile": "dockerfile", ".gitignore": "gitignore", ".env": "dotenv",
}


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive violates security or size constraints."""


@dataclass(frozen=True)
class ArchiveExtractionResult:
    destination: Path
    files_extracted: int
    total_expanded_bytes: int


@dataclass
class FileMetadata:
    path: str
    extension: str
    language: str
    size_bytes: int
    line_count: int
    sha256: str
    mime_type: str | None = None


@dataclass
class RepositoryInventory:
    root_path: str
    total_files: int
    total_size_bytes: int
    total_lines: int
    languages: dict[str, int]
    files: list[FileMetadata]
    ignored_files_count: int = 0
    ignored_sample: list[str] = field(default_factory=list)
    content_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["files"] = [asdict(f) for f in self.files]
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def read_gitignore(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    patterns: list[str] = []
    if gitignore.exists():
        try:
            for line in gitignore.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    patterns.append(stripped)
        except Exception:
            pass
    return patterns


def get_ignore_patterns(root: Path) -> list[str]:
    return [*DEFAULT_IGNORE_PATTERNS, *read_gitignore(root)]


def should_ignore(path: Path, root: Path, patterns: list[str]) -> bool:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True

    rel_str = str(rel)
    rel_parts = rel.parts
    for pattern in patterns:
        if pattern.endswith("/"):
            dir_pattern = pattern.rstrip("/")
            if any(fnmatch.fnmatch(part, dir_pattern) for part in rel_parts):
                return True
            if any(fnmatch.fnmatch(parent.name, dir_pattern) for parent in rel.parents):
                return True
        else:
            if fnmatch.fnmatch(rel.name, pattern) or fnmatch.fnmatch(rel_str, pattern):
                return True
            if any(fnmatch.fnmatch(part, pattern) for part in rel_parts):
                return True
    return False


def discover_files(
    root: Path,
    max_file_size: int = 10 * 1024 * 1024,
    follow_symlinks: bool = False,
) -> list[Path]:
    root = root.resolve()
    patterns = get_ignore_patterns(root)
    files: list[Path] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.is_symlink() and not follow_symlinks:
            continue
        if should_ignore(path, root, patterns):
            continue
        try:
            if path.stat().st_size > max_file_size:
                continue
        except OSError:
            continue
        files.append(path)

    files.sort(key=lambda p: str(p.relative_to(root)))
    return files


def get_file_count(root: Path, max_file_size: int = 10 * 1024 * 1024) -> int:
    return len(discover_files(root, max_file_size))


def guess_language(path: Path) -> str:
    return EXTENSION_LANGUAGE.get(path.suffix.lower(), "unknown")


def count_lines(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())
    except Exception:
        return 0


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
    except Exception:
        pass
    return hasher.hexdigest()


def extract_metadata(root: Path, file_path: Path) -> FileMetadata:
    rel_path = file_path.relative_to(root)
    mime_type, _ = mimetypes.guess_type(str(file_path))
    return FileMetadata(
        path=str(rel_path),
        extension=file_path.suffix.lower(),
        language=guess_language(file_path),
        size_bytes=file_path.stat().st_size,
        line_count=count_lines(file_path),
        sha256=compute_sha256(file_path),
        mime_type=mime_type,
    )


def compute_content_fingerprint(files: list[FileMetadata]) -> str:
    hasher = hashlib.sha256()
    for meta in sorted(files, key=lambda item: item.path):
        hasher.update(f"{meta.path}:{meta.sha256}\n".encode())
    return hasher.hexdigest()[:16]


def build_inventory(root: Path, max_file_size: int = 10 * 1024 * 1024) -> RepositoryInventory:
    root = root.resolve()
    files = discover_files(root, max_file_size)

    patterns = get_ignore_patterns(root)
    ignored_paths = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and should_ignore(p, root, patterns)
    )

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

    return RepositoryInventory(
        root_path=str(root),
        total_files=len(metadata_list),
        total_size_bytes=total_size,
        total_lines=total_lines,
        languages=dict(sorted(languages.items())),
        files=metadata_list,
        ignored_files_count=len(ignored_paths),
        ignored_sample=ignored_paths[:50],
        content_fingerprint=compute_content_fingerprint(metadata_list),
    )


def save_inventory(inventory: RepositoryInventory, output_path: Path) -> None:
    output_path.write_text(inventory.to_json(), encoding="utf-8")


def _validate_member_path(filename: str, max_depth: int) -> PurePosixPath:
    if not filename or filename.startswith(("/", "\\")):
        raise UnsafeArchiveError(f"Absolute path not permitted in archive: {filename!r}")
    normalized = filename.replace("\\", "/") if "\\" in filename else filename
    if len(normalized) >= 2 and normalized[1] == ":":
        raise UnsafeArchiveError(f"Drive path not permitted in archive: {filename!r}")

    parts = PurePosixPath(normalized).parts
    if not parts:
        raise UnsafeArchiveError("Empty archive member path")
    if ".." in parts:
        raise UnsafeArchiveError(f"Path traversal not permitted in archive: {filename!r}")

    clean_parts = [p for p in parts if p != "."]
    if len(clean_parts) > max_depth:
        raise UnsafeArchiveError(
            f"Archive nesting depth {len(clean_parts)} exceeds limit {max_depth}: {filename!r}"
        )
    return PurePosixPath(*clean_parts) if clean_parts else PurePosixPath(".")


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_zip_size_bytes: int = 50 * 1024 * 1024,
    max_expanded_bytes: int = 200 * 1024 * 1024,
    max_files: int = 5000,
    max_depth: int = 12,
) -> ArchiveExtractionResult:
    zip_path = Path(zip_path).resolve()
    dest_dir = Path(dest_dir).resolve()

    if not zip_path.exists() or not zip_path.is_file():
        raise UnsafeArchiveError(f"Archive file not found: {zip_path}")
    archive_size = zip_path.stat().st_size
    if archive_size > max_zip_size_bytes:
        raise UnsafeArchiveError(
            f"Archive size {archive_size} bytes exceeds limit {max_zip_size_bytes} bytes"
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix="codegraph_zip_", dir=str(dest_dir.parent)))
    files_extracted = 0
    total_expanded = 0

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            file_infos = [i for i in infos if not i.is_dir()]
            if len(file_infos) > max_files:
                raise UnsafeArchiveError(
                    f"Archive file count {len(file_infos)} exceeds limit {max_files}"
                )

            for info in infos:
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise UnsafeArchiveError(
                        f"Symlink entries are not permitted in archive: {info.filename!r}"
                    )

                rel_posix = _validate_member_path(info.filename, max_depth=max_depth)
                if str(rel_posix) == ".":
                    continue

                target_path = (staging_dir / Path(*rel_posix.parts)).resolve()
                if not target_path.is_relative_to(staging_dir.resolve()):
                    raise UnsafeArchiveError(
                        f"Resolved member escapes staging directory: {info.filename!r}"
                    )
                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                if info.file_size > max_expanded_bytes:
                    raise UnsafeArchiveError(
                        f"Member {info.filename!r} declared size exceeds expanded limit"
                    )

                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target_path.open("wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total_expanded += len(chunk)
                        if total_expanded > max_expanded_bytes:
                            raise UnsafeArchiveError(
                                f"Expanded archive size exceeds limit {max_expanded_bytes} bytes"
                            )
                        dst.write(chunk)
                files_extracted += 1

        top_entries = list(staging_dir.iterdir())
        source_root = (
            top_entries[0] if len(top_entries) == 1 and top_entries[0].is_dir() else staging_dir
        )
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(source_root), str(dest_dir))
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"Invalid ZIP archive: {exc}") from exc
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return ArchiveExtractionResult(
        destination=dest_dir,
        files_extracted=files_extracted,
        total_expanded_bytes=total_expanded,
    )
