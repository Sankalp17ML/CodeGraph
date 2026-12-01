"""Tests for ingestion module."""
from pathlib import Path

from app.ingestion import (
    DEFAULT_IGNORE_PATTERNS,
    discover_files,
    build_inventory,
    extract_metadata,
    guess_language,
)


class TestIgnore:
    """Test ignore pattern matching."""

    def test_default_patterns_exist(self) -> None:
        """Default ignore patterns should be defined."""
        assert len(DEFAULT_IGNORE_PATTERNS) > 0
        assert ".git" in DEFAULT_IGNORE_PATTERNS
        assert "__pycache__" in DEFAULT_IGNORE_PATTERNS
        assert "node_modules" in DEFAULT_IGNORE_PATTERNS

    def test_should_ignore_git(self) -> None:
        """Should ignore .git directory."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        from app.ingestion.ignore import get_ignore_patterns, should_ignore
        patterns = get_ignore_patterns(repo)
        git_dir = repo / ".git"
        assert should_ignore(git_dir, repo, patterns)

    def test_should_ignore_pycache(self) -> None:
        """Should ignore __pycache__."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        from app.ingestion.ignore import get_ignore_patterns, should_ignore
        patterns = get_ignore_patterns(repo)
        pycache = repo / "__pycache__"
        assert should_ignore(pycache, repo, patterns)

    def test_should_ignore_venv(self) -> None:
        """Should ignore virtual environments."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        from app.ingestion.ignore import get_ignore_patterns, should_ignore
        patterns = get_ignore_patterns(repo)
        venv = repo / ".venv"
        assert should_ignore(venv, repo, patterns)


class TestDiscovery:
    """Test file discovery."""

    def test_discover_fixture_repo(self) -> None:
        """Should discover files in fixture repo."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        files = discover_files(repo)
        
        assert len(files) > 0
        # Should find Python files
        py_files = [f for f in files if f.suffix == ".py"]
        assert len(py_files) >= 7  # auth/*.py, utils/*.py, tests/*.py
        # Should find README
        readme_files = [f for f in files if f.name == "README.md"]
        assert len(readme_files) == 1


class TestMetadata:
    """Test metadata extraction."""

    def test_extract_python_file(self) -> None:
        """Extract metadata for Python file."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "utils" / "helpers.py"
        meta = extract_metadata(repo, file_path)
        
        assert meta.path == "utils/helpers.py"
        assert meta.extension == ".py"
        assert meta.language == "python"
        assert meta.size_bytes > 0
        assert meta.line_count > 0
        assert len(meta.sha256) == 64

    def test_language_detection(self) -> None:
        """Test language detection for various extensions."""
        assert guess_language(Path("test.py")) == "python"
        assert guess_language(Path("test.js")) == "javascript"
        assert guess_language(Path("test.ts")) == "typescript"
        assert guess_language(Path("test.rs")) == "rust"
        assert guess_language(Path("test.unknown")) == "unknown"


class TestInventory:
    """Test inventory building."""

    def test_build_inventory_fixture(self) -> None:
        """Build inventory for fixture repo."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        inventory = build_inventory(repo)
        
        assert inventory.total_files > 0
        assert inventory.total_size_bytes > 0
        assert inventory.total_lines > 0
        assert "python" in inventory.languages
        assert "markdown" in inventory.languages

    def test_inventory_deterministic(self) -> None:
        """Same repo should produce identical inventory."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        inv1 = build_inventory(repo)
        inv2 = build_inventory(repo)
        
        assert inv1.total_files == inv2.total_files
        assert inv1.total_size_bytes == inv2.total_size_bytes
        assert inv1.languages == inv2.languages
