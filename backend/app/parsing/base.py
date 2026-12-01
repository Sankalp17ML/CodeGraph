"""Replaceable parser interface for CodeGraph."""

from pathlib import Path
from typing import Protocol

from .models import ModuleInfo


class CodeParser(Protocol):
    """Protocol for language-specific code parsers."""

    language: str

    def parse_file(self, file_path: Path, repo_root: Path) -> ModuleInfo | None:
        """Parse a single source file into structured symbols and imports."""
        ...
