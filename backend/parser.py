"""AST-based code parsing (never executes repository code)."""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ingestion import discover_files


@dataclass
class ImportInfo:
    module: str
    names: list[str]
    alias: str | None = None
    is_from_import: bool = False
    line_start: int = 0
    line_end: int = 0


@dataclass
class ParameterInfo:
    name: str
    type_annotation: str | None = None
    default_value: str | None = None
    is_vararg: bool = False
    is_kwarg: bool = False


@dataclass
class SymbolInfo:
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
    file_path: str
    module_name: str
    imports: list[ImportInfo] = field(default_factory=list)
    symbols: list[SymbolInfo] = field(default_factory=list)
    docstring: str | None = None
    line_count: int = 0
    is_test: bool = False


@dataclass
class ParseResult:
    modules: list[ModuleInfo] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    total_symbols: int = 0
    total_files: int = 0

    def add_module(self, module: ModuleInfo) -> None:
        self.modules.append(module)
        self.total_symbols += len(module.symbols)
        self.total_files += 1


class CodeParser(Protocol):
    language: str

    def parse_file(self, file_path: Path, repo_root: Path) -> ModuleInfo | None: ...


def _is_test_path(rel_path: Path) -> bool:
    name = rel_path.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return "tests" in rel_path.parts or "test" in rel_path.parts


def _extract_call_targets(node: ast.AST) -> list[str]:
    calls: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                calls.add(func.id)
            elif isinstance(func, ast.Attribute):
                calls.add(func.attr)
                if isinstance(func.value, ast.Name):
                    calls.add(f"{func.value.id}.{func.attr}")
    return sorted(calls)


class PythonParser:
    """Parse Python files using the built-in AST module."""

    language: str = "python"

    def __init__(self, include_source: bool = True, max_snippet_lines: int = 120):
        self.include_source = include_source
        self.max_snippet_lines = max_snippet_lines

    def parse_file(self, file_path: Path, repo_root: Path) -> ModuleInfo | None:
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(content, filename=str(file_path))
        except (OSError, SyntaxError):
            return None

        rel_path = file_path.resolve().relative_to(repo_root.resolve())
        module_name = str(rel_path).replace("/", ".").removesuffix(".py")
        module_is_test = _is_test_path(rel_path)

        module = ModuleInfo(
            file_path=str(rel_path),
            module_name=module_name,
            line_count=len(content.splitlines()),
            docstring=ast.get_docstring(tree),
            is_test=module_is_test,
        )
        source_lines = content.splitlines()

        for node in tree.body:
            if isinstance(node, ast.Import | ast.ImportFrom):
                module.imports.extend(self._extract_imports(node))
            elif isinstance(node, ast.FunctionDef):
                module.symbols.append(
                    self._extract_function(
                        node, source_lines, str(rel_path), module_is_test=module_is_test
                    )
                )
            elif isinstance(node, ast.AsyncFunctionDef):
                module.symbols.append(
                    self._extract_function(
                        node,
                        source_lines,
                        str(rel_path),
                        is_async=True,
                        module_is_test=module_is_test,
                    )
                )
            elif isinstance(node, ast.ClassDef):
                module.symbols.extend(
                    self._extract_class(
                        node, source_lines, str(rel_path), module_is_test=module_is_test
                    )
                )

        return module

    def _extract_imports(self, node: ast.Import | ast.ImportFrom) -> list[ImportInfo]:
        imports: list[ImportInfo] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    ImportInfo(
                        module=alias.name,
                        names=[alias.name],
                        alias=alias.asname,
                        is_from_import=False,
                        line_start=node.lineno,
                        line_end=node.end_lineno or node.lineno,
                    )
                )
        else:
            module_name = node.module or ""
            for alias in node.names:
                imports.append(
                    ImportInfo(
                        module=module_name,
                        names=[alias.name],
                        alias=alias.asname,
                        is_from_import=True,
                        line_start=node.lineno,
                        line_end=node.end_lineno or node.lineno,
                    )
                )
        return imports

    def _slice_snippet(self, source_lines: list[str], start_ln: int, end_ln: int) -> str | None:
        if not self.include_source:
            return None
        lines = source_lines[max(0, start_ln - 1) : min(len(source_lines), end_ln)]
        if len(lines) > self.max_snippet_lines:
            lines = [*lines[: self.max_snippet_lines], "..."]
        return "\n".join(lines)

    def _extract_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        source_lines: list[str],
        rel_file_path: str,
        is_async: bool = False,
        parent_class: str | None = None,
        module_is_test: bool = False,
    ) -> SymbolInfo:
        params: list[ParameterInfo] = [
            ParameterInfo(
                name=arg.arg,
                type_annotation=ast.unparse(arg.annotation) if arg.annotation else None,
            )
            for arg in node.args.args
        ]
        if node.args.vararg:
            params.append(
                ParameterInfo(
                    name=node.args.vararg.arg,
                    type_annotation=(
                        ast.unparse(node.args.vararg.annotation)
                        if node.args.vararg.annotation
                        else None
                    ),
                    is_vararg=True,
                )
            )
        if node.args.kwarg:
            params.append(
                ParameterInfo(
                    name=node.args.kwarg.arg,
                    type_annotation=(
                        ast.unparse(node.args.kwarg.annotation)
                        if node.args.kwarg.annotation
                        else None
                    ),
                    is_kwarg=True,
                )
            )

        if node.args.defaults:
            pos_count = len(node.args.args)
            offset = pos_count - len(node.args.defaults)
            for i, default in enumerate(node.args.defaults):
                idx = offset + i
                if 0 <= idx < pos_count:
                    params[idx].default_value = ast.unparse(default)

        symbol_type = "method" if parent_class else "function"
        if is_async:
            symbol_type = f"async_{symbol_type}"

        end_line = node.end_lineno or node.lineno
        return SymbolInfo(
            name=node.name,
            symbol_type=symbol_type,
            file_path=rel_file_path,
            line_start=node.lineno,
            line_end=end_line,
            docstring=ast.get_docstring(node),
            source_snippet=self._slice_snippet(source_lines, node.lineno, end_line),
            parameters=params,
            return_type=ast.unparse(node.returns) if node.returns else None,
            decorators=[ast.unparse(dec) for dec in node.decorator_list],
            parent_class=parent_class,
            calls=_extract_call_targets(node),
            is_test=module_is_test or node.name.startswith("test_"),
        )

    def _extract_class(
        self,
        node: ast.ClassDef,
        source_lines: list[str],
        rel_file_path: str,
        module_is_test: bool = False,
    ) -> list[SymbolInfo]:
        end_line = node.end_lineno or node.lineno
        is_test = module_is_test or node.name.startswith("Test")
        symbols: list[SymbolInfo] = [
            SymbolInfo(
                name=node.name,
                symbol_type="class",
                file_path=rel_file_path,
                line_start=node.lineno,
                line_end=end_line,
                docstring=ast.get_docstring(node),
                source_snippet=self._slice_snippet(source_lines, node.lineno, end_line),
                decorators=[ast.unparse(dec) for dec in node.decorator_list],
                bases=[ast.unparse(base) for base in node.bases],
                is_test=is_test,
            )
        ]

        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                symbols.append(
                    self._extract_function(
                        item,
                        source_lines,
                        rel_file_path,
                        parent_class=node.name,
                        module_is_test=is_test,
                    )
                )
            elif isinstance(item, ast.AsyncFunctionDef):
                symbols.append(
                    self._extract_function(
                        item,
                        source_lines,
                        rel_file_path,
                        is_async=True,
                        parent_class=node.name,
                        module_is_test=is_test,
                    )
                )
        return symbols


def parse_python_repository(
    repo_root: Path, max_file_size: int = 10 * 1024 * 1024
) -> ParseResult:
    result = ParseResult()
    parser = PythonParser()
    repo_root = repo_root.resolve()

    for file_path in discover_files(repo_root, max_file_size=max_file_size):
        if file_path.suffix != ".py":
            continue
        module = parser.parse_file(file_path, repo_root)
        if module:
            result.add_module(module)
        else:
            result.errors.append(f"Failed to parse: {file_path.relative_to(repo_root)}")

    return result
