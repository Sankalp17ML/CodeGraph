"""Code-aware, documentation-aware, and fallback chunking for CodeGraph."""

import hashlib
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ingestion import discover_files, guess_language
from parser import ModuleInfo, SymbolInfo, parse_python_repository

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
DOC_EXTENSIONS = {".md", ".rst"}


class ChunkType(StrEnum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    MODULE = "module"
    DOCUMENTATION = "documentation"
    FALLBACK = "fallback"


@dataclass
class ChunkMetadata:
    repository_id: str
    revision_id: str
    file_path: str
    language: str
    symbol_name: str | None = None
    symbol_type: str | None = None
    chunk_type: ChunkType = ChunkType.FALLBACK
    line_start: int = 0
    line_end: int = 0
    parent_chunk_id: str | None = None
    parent_class: str | None = None
    child_chunk_ids: list[str] = field(default_factory=list)
    import_edges: list[str] = field(default_factory=list)
    call_edges: list[str] = field(default_factory=list)
    docstring: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CodeChunk:
    id: str
    content: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": {
                "repository_id": self.metadata.repository_id,
                "revision_id": self.metadata.revision_id,
                "file_path": self.metadata.file_path,
                "language": self.metadata.language,
                "symbol_name": self.metadata.symbol_name,
                "symbol_type": self.metadata.symbol_type,
                "chunk_type": self.metadata.chunk_type.value,
                "line_start": self.metadata.line_start,
                "line_end": self.metadata.line_end,
                "parent_chunk_id": self.metadata.parent_chunk_id,
                "parent_class": self.metadata.parent_class,
                "child_chunk_ids": self.metadata.child_chunk_ids,
                "import_edges": self.metadata.import_edges,
                "call_edges": self.metadata.call_edges,
                "docstring": self.metadata.docstring,
                "extra": self.metadata.extra,
            },
            "embedding": self.embedding,
        }


def generate_chunk_id(content: str, file_path: str, symbol_name: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"{file_path}:{symbol_name}:{content}".encode())
    return hasher.hexdigest()[:16]


def chunk_function(
    symbol: SymbolInfo, module: ModuleInfo, repo_id: str, revision_id: str
) -> CodeChunk:
    metadata = ChunkMetadata(
        repository_id=repo_id,
        revision_id=revision_id,
        file_path=module.file_path,
        language="python",
        symbol_name=symbol.name,
        symbol_type=symbol.symbol_type,
        chunk_type=ChunkType.FUNCTION if "function" in symbol.symbol_type else ChunkType.METHOD,
        line_start=symbol.line_start,
        line_end=symbol.line_end,
        parent_class=symbol.parent_class,
        call_edges=list(symbol.calls),
        docstring=symbol.docstring,
        extra={"is_test": symbol.is_test},
    )
    return CodeChunk(
        id=generate_chunk_id(symbol.source_snippet or "", module.file_path, symbol.name),
        content=symbol.source_snippet or "",
        metadata=metadata,
    )


def chunk_class(
    symbol: SymbolInfo,
    module: ModuleInfo,
    repo_id: str,
    revision_id: str,
    method_chunks: list[CodeChunk],
) -> CodeChunk:
    class_content = symbol.source_snippet or f"class {symbol.name}:\n    pass"
    metadata = ChunkMetadata(
        repository_id=repo_id,
        revision_id=revision_id,
        file_path=module.file_path,
        language="python",
        symbol_name=symbol.name,
        symbol_type="class",
        chunk_type=ChunkType.CLASS,
        line_start=symbol.line_start,
        line_end=symbol.line_end,
        child_chunk_ids=[c.id for c in method_chunks],
        docstring=symbol.docstring,
        extra={"bases": list(symbol.bases), "is_test": symbol.is_test},
    )
    return CodeChunk(
        id=generate_chunk_id(class_content, module.file_path, symbol.name),
        content=class_content,
        metadata=metadata,
    )


def chunk_module(
    module: ModuleInfo,
    repo_id: str,
    revision_id: str,
    symbol_chunks: list[CodeChunk],
) -> CodeChunk:
    content_parts: list[str] = []
    if module.docstring:
        content_parts.append(f'"""{module.docstring}"""')
    if module.imports:
        import_lines = [
            f"from {imp.module} import {', '.join(imp.names)}"
            if imp.is_from_import
            else f"import {imp.module}"
            for imp in module.imports
        ]
        content_parts.append("\n".join(import_lines))

    content = "\n\n".join(content_parts) if content_parts else f"# Module: {module.module_name}"
    metadata = ChunkMetadata(
        repository_id=repo_id,
        revision_id=revision_id,
        file_path=module.file_path,
        language="python",
        symbol_name=module.module_name,
        symbol_type="module",
        chunk_type=ChunkType.MODULE,
        line_start=1,
        line_end=max(1, module.line_count),
        child_chunk_ids=[c.id for c in symbol_chunks],
        import_edges=sorted({imp.module for imp in module.imports if imp.module}),
        docstring=module.docstring,
        extra={"is_test": module.is_test},
    )
    return CodeChunk(
        id=generate_chunk_id(content, module.file_path, module.module_name),
        content=content,
        metadata=metadata,
    )


def chunk_documentation(
    file_path: Path,
    repo_root: Path,
    repo_id: str,
    revision_id: str,
    max_chunk_lines: int = 100,
) -> list[CodeChunk]:
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    if not lines:
        return []

    rel_path = str(file_path.resolve().relative_to(repo_root.resolve()))
    language = guess_language(file_path)

    sections: list[tuple[str, int, int, list[str]]] = []
    current_title = Path(rel_path).name
    current_start = 1
    current_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match and current_lines:
            sections.append((current_title, current_start, idx - 1, current_lines))
            current_title = match.group(2).strip()
            current_start = idx
            current_lines = [line]
        else:
            if match and not current_lines:
                current_title = match.group(2).strip()
                current_start = idx
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_start, len(lines), current_lines))

    chunks: list[CodeChunk] = []
    for title, sec_start, sec_end, sec_lines in sections:
        for offset in range(0, len(sec_lines), max_chunk_lines):
            window = sec_lines[offset : offset + max_chunk_lines]
            text = "\n".join(window)
            if not text.strip():
                continue
            win_start = sec_start + offset
            win_end = min(sec_end, win_start + len(window) - 1)
            label = title if offset == 0 else f"{title} (part {offset // max_chunk_lines + 1})"
            chunks.append(
                CodeChunk(
                    id=generate_chunk_id(text, rel_path, f"doc:{win_start}:{label}"),
                    content=text,
                    metadata=ChunkMetadata(
                        repository_id=repo_id,
                        revision_id=revision_id,
                        file_path=rel_path,
                        language=language,
                        symbol_name=label,
                        symbol_type="section",
                        chunk_type=ChunkType.DOCUMENTATION,
                        line_start=win_start,
                        line_end=win_end,
                    ),
                )
            )
    return chunks


def chunk_fallback(
    file_path: Path,
    repo_root: Path,
    repo_id: str,
    revision_id: str,
    max_chunk_lines: int = 100,
) -> list[CodeChunk]:
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    rel_path = file_path.resolve().relative_to(repo_root.resolve())
    language = guess_language(file_path)
    chunks: list[CodeChunk] = []

    for i in range(0, len(lines), max_chunk_lines):
        chunk_content = "\n".join(lines[i : i + max_chunk_lines])
        if not chunk_content.strip():
            continue
        chunks.append(
            CodeChunk(
                id=generate_chunk_id(chunk_content, str(rel_path), f"fallback_{i}"),
                content=chunk_content,
                metadata=ChunkMetadata(
                    repository_id=repo_id,
                    revision_id=revision_id,
                    file_path=str(rel_path),
                    language=language,
                    chunk_type=ChunkType.FALLBACK,
                    line_start=i + 1,
                    line_end=min(i + max_chunk_lines, len(lines)),
                ),
            )
        )
    return chunks


class Chunker:
    def __init__(
        self,
        repo_id: str,
        revision_id: str,
        repo_root: Path,
        max_fallback_lines: int = 100,
    ):
        self.repo_id = repo_id
        self.revision_id = revision_id
        self.repo_root = repo_root.resolve()
        self.max_fallback_lines = max_fallback_lines

    def chunk_repository(self) -> list[CodeChunk]:
        all_chunks: list[CodeChunk] = []
        parse_result = parse_python_repository(self.repo_root)
        for module in parse_result.modules:
            all_chunks.extend(self._chunk_module(module))

        python_files = {(self.repo_root / m.file_path).resolve() for m in parse_result.modules}
        for file_path in discover_files(self.repo_root):
            resolved = file_path.resolve()
            if resolved in python_files:
                continue
            if resolved.suffix.lower() in DOC_EXTENSIONS:
                all_chunks.extend(
                    chunk_documentation(
                        resolved,
                        self.repo_root,
                        self.repo_id,
                        self.revision_id,
                        self.max_fallback_lines,
                    )
                )
            else:
                all_chunks.extend(
                    chunk_fallback(
                        resolved,
                        self.repo_root,
                        self.repo_id,
                        self.revision_id,
                        self.max_fallback_lines,
                    )
                )
        return all_chunks

    def _chunk_module(self, module: ModuleInfo) -> list[CodeChunk]:
        chunks: list[CodeChunk] = []
        function_chunks: list[CodeChunk] = []
        for symbol in module.symbols:
            if symbol.symbol_type in ("function", "method", "async_function", "async_method"):
                ch = chunk_function(symbol, module, self.repo_id, self.revision_id)
                chunks.append(ch)
                function_chunks.append(ch)

        for symbol in module.symbols:
            if symbol.symbol_type == "class":
                method_chunks = [c for c in function_chunks if c.metadata.parent_class == symbol.name]
                class_id = generate_chunk_id(
                    symbol.source_snippet or f"class {symbol.name}:\n    pass",
                    module.file_path,
                    symbol.name,
                )
                for mc in method_chunks:
                    mc.metadata.parent_chunk_id = class_id
                chunks.append(
                    chunk_class(symbol, module, self.repo_id, self.revision_id, method_chunks)
                )

        symbol_chunks = [
            c
            for c in chunks
            if c.metadata.chunk_type in (ChunkType.FUNCTION, ChunkType.METHOD, ChunkType.CLASS)
        ]
        chunks.append(chunk_module(module, self.repo_id, self.revision_id, symbol_chunks))
        return chunks


def chunk_repository(
    repo_root: Path,
    repo_id: str,
    revision_id: str,
    max_fallback_lines: int = 100,
) -> list[CodeChunk]:
    return Chunker(repo_id, revision_id, repo_root, max_fallback_lines).chunk_repository()
