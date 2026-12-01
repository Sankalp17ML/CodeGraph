"""Data models for parsed code entities."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImportInfo:
    """Represents an import statement."""

    module: str
    names: list[str]
    alias: str | None = None
    is_from_import: bool = False
    line_start: int = 0
    line_end: int = 0


@dataclass
class ParameterInfo:
    """Function/method parameter."""

    name: str
    type_annotation: str | None = None
    default_value: str | None = None
    is_vararg: bool = False
    is_kwarg: bool = False


@dataclass
class SymbolInfo:
    """Base class for parsed symbols (functions, classes, methods)."""

    name: str
    symbol_type: str
    file_path: str
    line_start: int
    line_end: int
    docstring: str | None = None
    source_snippet: str | None = None
    parameters: list[ParameterInfo] = field(default_factory=list)
    return_type: str | None = None
    decorators: list[str] = field(default_factory=list)
    parent_class: str | None = None
    calls: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    is_test: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModuleInfo:
    """Parsed module information."""

    file_path: str
    module_name: str
    imports: list[ImportInfo] = field(default_factory=list)
    symbols: list[SymbolInfo] = field(default_factory=list)
    docstring: str | None = None
    line_count: int = 0
    is_test: bool = False


@dataclass
class ParseResult:
    """Result of parsing a file or repository."""

    modules: list[ModuleInfo] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    total_symbols: int = 0
    total_files: int = 0

    def add_module(self, module: ModuleInfo) -> None:
        self.modules.append(module)
        self.total_symbols += len(module.symbols)
        self.total_files += 1
