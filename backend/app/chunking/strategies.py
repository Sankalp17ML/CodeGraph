"""Chunking strategies for different code and documentation constructs."""

import hashlib
import re
from pathlib import Path

from ..ingestion.metadata import guess_language
from ..parsing.models import ModuleInfo, SymbolInfo
from .models import ChunkMetadata, ChunkType, CodeChunk

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def generate_chunk_id(content: str, file_path: str, symbol_name: str) -> str:
    """Generate stable chunk ID from file path, symbol name, and content."""
    hasher = hashlib.sha256()
    hasher.update(f"{file_path}:{symbol_name}:{content}".encode())
    return hasher.hexdigest()[:16]


def chunk_function(
    symbol: SymbolInfo,
    module: ModuleInfo,
    repo_id: str,
    revision_id: str,
) -> CodeChunk:
    """Create chunk for a function or method, preserving call targets."""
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
        parent_chunk_id=None,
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
    """Create chunk for a class with base-class and child-method metadata."""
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
    """Create module-level chunk (docstring + imports)."""
    content_parts: list[str] = []
    if module.docstring:
        content_parts.append(f'"""{module.docstring}"""')
    if module.imports:
        import_lines = []
        for imp in module.imports:
            if imp.is_from_import:
                names = ", ".join(imp.names)
                import_lines.append(f"from {imp.module} import {names}")
            else:
                import_lines.append(f"import {imp.module}")
        content_parts.append("\n".join(import_lines))

    content = "\n\n".join(content_parts) if content_parts else f"# Module: {module.module_name}"
    import_targets = sorted({imp.module for imp in module.imports if imp.module})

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
        import_edges=import_targets,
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
    """Chunk Markdown/RST documentation by headings while preserving exact line spans."""
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    lines = content.splitlines()
    if not lines:
        return []

    rel_path = str(file_path.resolve().relative_to(repo_root.resolve()))
    language = guess_language(file_path)

    # Identify heading boundaries (1-indexed line numbers)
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
            symbol_label = (
                title if offset == 0 else f"{title} (part {offset // max_chunk_lines + 1})"
            )
            metadata = ChunkMetadata(
                repository_id=repo_id,
                revision_id=revision_id,
                file_path=rel_path,
                language=language,
                symbol_name=symbol_label,
                symbol_type="section",
                chunk_type=ChunkType.DOCUMENTATION,
                line_start=win_start,
                line_end=win_end,
            )
            chunks.append(
                CodeChunk(
                    id=generate_chunk_id(text, rel_path, f"doc:{win_start}:{symbol_label}"),
                    content=text,
                    metadata=metadata,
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
    """Fallback line-window chunking for non-Python or unparsable files."""
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    lines = content.splitlines()
    chunks: list[CodeChunk] = []
    rel_path = file_path.resolve().relative_to(repo_root.resolve())
    language = guess_language(file_path)

    for i in range(0, len(lines), max_chunk_lines):
        chunk_lines = lines[i : i + max_chunk_lines]
        chunk_content = "\n".join(chunk_lines)
        if not chunk_content.strip():
            continue

        metadata = ChunkMetadata(
            repository_id=repo_id,
            revision_id=revision_id,
            file_path=str(rel_path),
            language=language,
            chunk_type=ChunkType.FALLBACK,
            line_start=i + 1,
            line_end=min(i + max_chunk_lines, len(lines)),
        )
        chunks.append(
            CodeChunk(
                id=generate_chunk_id(chunk_content, str(rel_path), f"fallback_{i}"),
                content=chunk_content,
                metadata=metadata,
            )
        )

    return chunks
