"""Tests for AST code parsing (never executing repo code) and code-aware chunking."""

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from chunker import ChunkType, chunk_repository, generate_chunk_id  # noqa: E402
from parser import PythonParser, parse_python_repository  # noqa: E402


def _create_sample_repo(root: Path) -> Path:
    (root / "auth").mkdir(parents=True)
    (root / "auth" / "models.py").write_text(
        "class User:\n    def check_password(self, raw: str) -> bool:\n        return bool(raw)\n",
        encoding="utf-8",
    )
    (root / "auth" / "handlers.py").write_text(
        "from auth.models import User\n\n"
        "def authenticate(u: User, pw: str) -> bool:\n    return u.check_password(pw)\n\n"
        "def login(u: User, pw: str) -> bool:\n    return authenticate(u, pw)\n",
        encoding="utf-8",
    )
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_auth.py").write_text(
        "from auth.handlers import login\n\n"
        "def test_login() -> None:\n    assert callable(login)\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Auth Service\nHandles user login.\n", encoding="utf-8")
    return root


def test_python_parser_extracts_symbols_imports_calls_and_errors(tmp_path: Path) -> None:
    code = '''"""Service module."""

import os
from auth.models import User as AppUser

class AdminUser(AppUser):
    """Admin role."""

    async def grant(self, target: str, level: int = 1) -> bool:
        """Grant permission."""
        return audit_log(target, level)

def audit_log(target: str, level: int) -> bool:
    return bool(target and level)
'''
    mod_file = tmp_path / "service.py"
    mod_file.write_text(code, encoding="utf-8")
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")

    parser = PythonParser()
    mod = parser.parse_file(mod_file, tmp_path)
    assert mod is not None
    assert mod.docstring == "Service module."
    assert len(mod.imports) == 2
    assert mod.imports[1].module == "auth.models"
    assert mod.imports[1].names == ["User"]
    assert mod.imports[1].alias == "AppUser"

    class_sym = next(s for s in mod.symbols if s.symbol_type == "class")
    assert class_sym.name == "AdminUser"
    assert class_sym.bases == ["AppUser"]

    method_sym = next(s for s in mod.symbols if s.symbol_type == "async_method")
    assert method_sym.name == "grant"
    assert method_sym.parent_class == "AdminUser"
    assert [p.name for p in method_sym.parameters] == ["self", "target", "level"]
    assert "audit_log" in method_sym.calls

    res = parse_python_repository(tmp_path)
    assert len(res.errors) == 1
    assert "broken.py" in res.errors[0]


def test_parse_does_not_execute_side_effects(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    (tmp_path / "evil.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\ndef harmless():\n    return 42\n",
        encoding="utf-8",
    )
    res = parse_python_repository(tmp_path)
    assert not marker.exists()
    assert res.total_symbols == 1


def test_chunk_repository_structure_and_determinism(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path / "sample")
    chunks_a = chunk_repository(repo, repo_id="r1", revision_id="rev1")
    chunks_b = chunk_repository(repo, repo_id="r1", revision_id="rev1")
    assert [c.id for c in chunks_a] == [c.id for c in chunks_b]

    types = {c.metadata.chunk_type for c in chunks_a}
    assert {
        ChunkType.MODULE,
        ChunkType.CLASS,
        ChunkType.FUNCTION,
        ChunkType.METHOD,
        ChunkType.DOCUMENTATION,
    } <= types

    class_chunks = {
        c.metadata.symbol_name: c for c in chunks_a if c.metadata.chunk_type == ChunkType.CLASS
    }
    method_chunks = [
        c
        for c in chunks_a
        if c.metadata.chunk_type == ChunkType.METHOD and c.metadata.parent_class == "User"
    ]
    assert method_chunks
    assert method_chunks[0].metadata.parent_chunk_id == class_chunks["User"].id

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "notes.txt").write_text("\n".join(f"line {i}" for i in range(45)), encoding="utf-8")
    fallback_chunks = chunk_repository(
        plain_dir, repo_id="r2", revision_id="rev2", max_fallback_lines=20
    )
    assert len(fallback_chunks) == 3
    assert all(c.metadata.chunk_type == ChunkType.FALLBACK for c in fallback_chunks)
    assert generate_chunk_id("abc", "f.py", "s") == generate_chunk_id("abc", "f.py", "s")
