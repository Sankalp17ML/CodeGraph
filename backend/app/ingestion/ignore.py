"""Ignore pattern matching for repository ingestion."""
import fnmatch
from pathlib import Path

# Built-in ignore patterns (always applied)
DEFAULT_IGNORE_PATTERNS: list[str] = [
    # Version control
    ".git",
    ".git/**",
    ".svn",
    ".hg",
    # Python
    "__pycache__",
    "__pycache__/**",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".coverage",
    "htmlcov",
    "*.egg-info",
    "dist",
    "build",
    # Virtual environments
    ".venv",
    "venv",
    "env",
    ".env",
    "env/**",
    ".venv/**",
    "venv/**",
    # IDE/Editor
    ".vscode",
    ".idea",
    "*.swp",
    "*.swo",
    "*~",
    # OS
    ".DS_Store",
    "Thumbs.db",
    # Secrets/Keys (never index)
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.crt",
    "*.cer",
    "*.p7b",
    "*.p7c",
    ".env*",
    "secrets*",
    "credentials*",
    # Archives/large files
    "*.zip",
    "*.tar",
    "*.gz",
    "*.tgz",
    "*.rar",
    "*.7z",
    # Node
    "node_modules",
    "node_modules/**",
    "*.log",
    "npm-debug.log*",
    # Data (local only)
    "data/**",
    "*.db",
    "*.faiss",
    "*.pkl",
]


def read_gitignore(root: Path) -> list[str]:
    """Read .gitignore patterns from repository root."""
    gitignore = root / ".gitignore"
    patterns: list[str] = []
    if gitignore.exists():
        try:
            content = gitignore.read_text(encoding="utf-8", errors="ignore")
            for line in content.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    patterns.append(line)
        except Exception:
            pass  # Ignore read errors
    return patterns


def should_ignore(path: Path, root: Path, patterns: list[str]) -> bool:
    """Check if a path matches any ignore pattern."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True  # Outside root

    rel_str = str(rel)
    rel_parts = rel.parts

    for pattern in patterns:
        # Handle directory patterns (ending with /)
        if pattern.endswith("/"):
            dir_pattern = pattern.rstrip("/")
            if any(fnmatch.fnmatch(part, dir_pattern) for part in rel_parts):
                return True
            # Also check if any parent directory matches
            for parent in rel.parents:
                if fnmatch.fnmatch(parent.name, dir_pattern):
                    return True
        else:
            # File or directory name match
            if fnmatch.fnmatch(rel.name, pattern):
                return True
            # Full relative path match
            if fnmatch.fnmatch(rel_str, pattern):
                return True
            # Match any part of the path
            if any(fnmatch.fnmatch(part, pattern) for part in rel_parts):
                return True
    return False


def get_ignore_patterns(root: Path) -> list[str]:
    """Combine built-in patterns with .gitignore patterns."""
    patterns = DEFAULT_IGNORE_PATTERNS.copy()
    patterns.extend(read_gitignore(root))
    return patterns
