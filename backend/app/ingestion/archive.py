"""Safe ZIP archive validation and extraction against traversal and archive bombs."""

import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive violates security or size constraints."""


@dataclass(frozen=True)
class ArchiveExtractionResult:
    """Summary of a safe archive extraction."""

    destination: Path
    files_extracted: int
    total_expanded_bytes: int


def _is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    """Check UNIX mode bits stored in ZipInfo.external_attr for symlinks."""
    unix_mode = info.external_attr >> 16
    return stat.S_ISLNK(unix_mode)


def _validate_member_path(filename: str, max_depth: int) -> PurePosixPath:
    """Validate an archive member path for traversal, absolute paths, and depth."""
    if not filename or filename.startswith(("/", "\\")):
        raise UnsafeArchiveError(f"Absolute path not permitted in archive: {filename!r}")
    normalized = filename.replace("\\", "/") if "\\" in filename else filename

    # Reject Windows drive-letter prefixes (e.g. C:/foo)
    if len(normalized) >= 2 and normalized[1] == ":":
        raise UnsafeArchiveError(f"Drive path not permitted in archive: {filename!r}")

    posix_path = PurePosixPath(normalized)
    parts = posix_path.parts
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
    """Safely extract a ZIP archive into dest_dir using staging + strict limits."""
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
                if _is_symlink_zipinfo(info):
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

        # If the archive wraps everything in a single top-level directory, unwrap it cleanly
        top_entries = list(staging_dir.iterdir())
        source_root = staging_dir
        if len(top_entries) == 1 and top_entries[0].is_dir():
            source_root = top_entries[0]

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
