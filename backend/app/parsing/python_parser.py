"""Python AST-based parser for code intelligence (never executes repository code)."""

import ast
from pathlib import Path

from ..ingestion import discover_files
from .models import (
    ImportInfo,
    ModuleInfo,
    ParameterInfo,
    ParseResult,
    SymbolInfo,
)


def _is_test_path(rel_path: Path) -> bool:
    """Heuristically identify Python test modules from path/filename."""
    name = rel_path.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return "tests" in rel_path.parts or "test" in rel_path.parts


def _extract_call_targets(node: ast.AST) -> list[str]:
    """Extract sorted unique callee names referenced inside an AST subtree."""
    calls: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                calls.add(func.id)
            elif isinstance(func, ast.Attribute):
                # Keep both qualified suffix (obj.method) and bare method name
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
        """Parse a single Python file without executing it."""
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return None

        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError:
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
                        node,
                        source_lines,
                        str(rel_path),
                        module_is_test=module_is_test,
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
                        node,
                        source_lines,
                        str(rel_path),
                        module_is_test=module_is_test,
                    )
                )

        return module

    def _extract_imports(self, node: ast.Import | ast.ImportFrom) -> list[ImportInfo]:
        """Extract import information from AST node."""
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

    def _extract_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        source_lines: list[str],
        rel_file_path: str,
        is_async: bool = False,
        parent_class: str | None = None,
        module_is_test: bool = False,
    ) -> SymbolInfo:
        """Extract function/method information including parameters and call targets."""
        params: list[ParameterInfo] = []

        for arg in node.args.args:
            annotation = ast.unparse(arg.annotation) if arg.annotation else None
            params.append(ParameterInfo(name=arg.arg, type_annotation=annotation))

        if node.args.vararg:
            annotation = (
                ast.unparse(node.args.vararg.annotation)
                if node.args.vararg.annotation
                else None
            )
            params.append(
                ParameterInfo(name=node.args.vararg.arg, type_annotation=annotation, is_vararg=True)
            )

        if node.args.kwarg:
            annotation = (
                ast.unparse(node.args.kwarg.annotation)
                if node.args.kwarg.annotation
                else None
            )
            params.append(
                ParameterInfo(name=node.args.kwarg.arg, type_annotation=annotation, is_kwarg=True)
            )

        defaults = node.args.defaults
        if defaults:
            # Align positional defaults against non-vararg/kwarg positional args
            pos_count = len(node.args.args)
            offset = pos_count - len(defaults)
            for i, default in enumerate(defaults):
                idx = offset + i
                if 0 <= idx < pos_count:
                    params[idx].default_value = ast.unparse(default)

        decorators = [ast.unparse(dec) for dec in node.decorator_list]
        return_type = ast.unparse(node.returns) if node.returns else None

        snippet = None
        if self.include_source:
            start = max(0, node.lineno - 1)
            end = min(len(source_lines), node.end_lineno or node.lineno)
            snippet_lines = source_lines[start:end]
            if len(snippet_lines) > self.max_snippet_lines:
                snippet_lines = snippet_lines[: self.max_snippet_lines] + ["..."]
            snippet = "\n".join(snippet_lines)

        symbol_type = "method" if parent_class else "function"
        if is_async:
            symbol_type = f"async_{symbol_type}"

        calls = _extract_call_targets(node)
        is_test = module_is_test or node.name.startswith("test_")

        return SymbolInfo(
            name=node.name,
            symbol_type=symbol_type,
            file_path=rel_file_path,
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno,
            docstring=ast.get_docstring(node),
            source_snippet=snippet,
            parameters=params,
            return_type=return_type,
            decorators=decorators,
            parent_class=parent_class,
            calls=calls,
            is_test=is_test,
        )

    def _extract_class(
        self,
        node: ast.ClassDef,
        source_lines: list[str],
        rel_file_path: str,
        module_is_test: bool = False,
    ) -> list[SymbolInfo]:
        """Extract class, base classes, and its methods."""
        symbols: list[SymbolInfo] = []
        decorators = [ast.unparse(dec) for dec in node.decorator_list]
        bases = [ast.unparse(base) for base in node.bases]

        snippet = None
        if self.include_source:
            start = max(0, node.lineno - 1)
            end = min(len(source_lines), node.end_lineno or node.lineno)
            snippet_lines = source_lines[start:end]
            if len(snippet_lines) > self.max_snippet_lines:
                snippet_lines = snippet_lines[: self.max_snippet_lines] + ["..."]
            snippet = "\n".join(snippet_lines)

        is_test = module_is_test or node.name.startswith("Test")
        class_symbol = SymbolInfo(
            name=node.name,
            symbol_type="class",
            file_path=rel_file_path,
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno,
            docstring=ast.get_docstring(node),
            source_snippet=snippet,
            decorators=decorators,
            bases=bases,
            is_test=is_test,
        )
        symbols.append(class_symbol)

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
    """Parse all discovered Python files in a repository (respecting ignore rules)."""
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
