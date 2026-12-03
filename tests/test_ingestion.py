"""Tests for repository discovery, ignore rules, deterministic inventory, and safe ZIP extraction."""

import sys
import zipfile
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from ingestion import (  # noqa: E402
    DEFAULT_IGNORE_PATTERNS,
    UnsafeArchiveError,
    build_inventory,
    discover_files,
    extract_metadata,
    get_ignore_patterns,
    guess_language,
    safe_extract_zip,
    should_ignore,
)


def _create_sample_repo(root: Path) -> Path:
    (root / "auth").mkdir(parents=True)
    (root / "auth" / "handlers.py").write_text(
        "def authenticate(user, pw):\n    return bool(user and pw)\n\n"
        "def login(user, pw):\n    return authenticate(user, pw)\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Sample Repo\nAuthentication module.\n", encoding="utf-8")
    return root


def test_discover_and_ignore_patterns(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00\x01")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("module.exports = {}\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("*.tmp\nsecrets/\n", encoding="utf-8")
    (tmp_path / "scratch.tmp").write_text("temp", encoding="utf-8")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "key.txt").write_text("secret", encoding="utf-8")

    patterns = get_ignore_patterns(tmp_path)
    for pat in DEFAULT_IGNORE_PATTERNS[:3]:
        assert pat in patterns

    assert should_ignore(tmp_path / "scratch.tmp", tmp_path, patterns)
    assert should_ignore(tmp_path / "secrets" / "key.txt", tmp_path, patterns)

    files = discover_files(tmp_path)
    rel_paths = [str(p.relative_to(tmp_path)) for p in files]
    assert "src/app.py" in rel_paths
    assert ".gitignore" in rel_paths
    assert "scratch.tmp" not in rel_paths
    assert "secrets/key.txt" not in rel_paths


def test_discover_skips_symlinks_and_oversized_files(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "huge.txt").write_text("a" * 500, encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("y = 2\n", encoding="utf-8")
    link = tmp_path / "linked.py"
    link.symlink_to(outside)

    files = discover_files(tmp_path, max_file_size=100)
    names = [p.name for p in files]
    assert "main.py" in names
    assert "huge.txt" not in names
    assert "linked.py" not in names


def test_inventory_determinism_and_metadata(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path / "repo")
    assert guess_language(Path("foo.py")) == "python"
    assert guess_language(Path("README.md")) == "markdown"
    assert guess_language(Path("unknown.xyz")) == "unknown"

    inv_a = build_inventory(repo)
    inv_b = build_inventory(repo)
    assert inv_a.total_files == inv_b.total_files == 2
    assert inv_a.content_fingerprint == inv_b.content_fingerprint
    assert "python" in inv_a.languages

    meta = extract_metadata(repo, repo / "auth" / "handlers.py")
    assert meta.path == "auth/handlers.py"
    assert meta.language == "python"
    assert meta.line_count > 0
    assert len(meta.sha256) == 64


def test_safe_extract_zip_valid_and_strips_common_top_dir(tmp_path: Path) -> None:
    archive = tmp_path / "repo.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("my-repo/src/main.py", "def run():\n    return 1\n")
        zf.writestr("my-repo/README.md", "# My Repo\n")

    dest = tmp_path / "extracted"
    res = safe_extract_zip(archive, dest)
    assert res.files_extracted == 2
    assert (dest / "src" / "main.py").exists()
    assert (dest / "README.md").exists()


@pytest.mark.parametrize(
    ("member_name", "expected_msg"),
    [
        ("../evil.py", "traversal"),
        ("sub/../../evil.py", "traversal"),
        ("/etc/passwd", "Absolute"),
        ("a/b/c/d.py", "depth"),
    ],
)
def test_safe_extract_zip_rejects_unsafe_paths(
    tmp_path: Path, member_name: str, expected_msg: str
) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(member_name, "bad content")

    with pytest.raises(UnsafeArchiveError, match=expected_msg):
        safe_extract_zip(archive, tmp_path / "out", max_depth=2)


def test_safe_extract_zip_rejects_symlink_and_limits(tmp_path: Path) -> None:
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("link.py")
        info.create_system = 3
        info.external_attr = (0o120777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(UnsafeArchiveError, match="Symlink"):
        safe_extract_zip(sym_zip, tmp_path / "sym_out")

    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for i in range(5):
            zf.writestr(f"f{i}.py", f"x = {i}\n")

    with pytest.raises(UnsafeArchiveError, match="file count"):
        safe_extract_zip(many_zip, tmp_path / "many_out", max_files=3)

    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", "A" * 2048)

    with pytest.raises(UnsafeArchiveError, match="expanded limit"):
        safe_extract_zip(bomb_zip, tmp_path / "bomb_out", max_expanded_bytes=512)
