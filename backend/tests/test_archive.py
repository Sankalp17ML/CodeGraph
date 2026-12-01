"""Tests for safe ZIP archive validation and extraction."""

import stat
import zipfile
from pathlib import Path

import pytest

from app.ingestion import UnsafeArchiveError, safe_extract_zip


def test_safe_extract_valid_zip_unwraps_single_root(tmp_path: Path) -> None:
    zip_path = tmp_path / "repo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("myrepo/main.py", "def hello():\n    return 'hi'\n")
        zf.writestr("myrepo/README.md", "# MyRepo\n")

    dest = tmp_path / "extracted"
    result = safe_extract_zip(zip_path, dest)

    assert result.files_extracted == 2
    assert (dest / "main.py").exists()
    assert (dest / "README.md").exists()


def test_reject_path_traversal(tmp_path: Path) -> None:
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../escape.txt", "bad")

    with pytest.raises(UnsafeArchiveError, match="Path traversal"):
        safe_extract_zip(zip_path, tmp_path / "out")


def test_reject_absolute_path(tmp_path: Path) -> None:
    zip_path = tmp_path / "abs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("/etc/passwd", "bad")

    with pytest.raises(UnsafeArchiveError, match="Absolute path"):
        safe_extract_zip(zip_path, tmp_path / "out")


def test_reject_symlink_entry(tmp_path: Path) -> None:
    zip_path = tmp_path / "sym.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        info = zipfile.ZipInfo("link.py")
        info.create_system = 3  # Unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(UnsafeArchiveError, match="Symlink"):
        safe_extract_zip(zip_path, tmp_path / "out")


def test_reject_expanded_size_limit(tmp_path: Path) -> None:
    zip_path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", "A" * 5000)

    with pytest.raises(UnsafeArchiveError, match="exceeds"):
        safe_extract_zip(zip_path, tmp_path / "out", max_expanded_bytes=1024)


def test_reject_file_count_limit(tmp_path: Path) -> None:
    zip_path = tmp_path / "many.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(5):
            zf.writestr(f"f{i}.py", "pass\n")

    with pytest.raises(UnsafeArchiveError, match="file count"):
        safe_extract_zip(zip_path, tmp_path / "out", max_files=3)
