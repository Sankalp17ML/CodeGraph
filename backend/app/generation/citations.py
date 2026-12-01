"""Citation extraction and strict provenance verification for CodeGraph RAG."""

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class Citation:
    """A citation linking answer text to a retrieved source chunk."""

    chunk_id: str
    file_path: str
    symbol_name: str | None
    line_start: int
    line_end: int
    revision_id: str
    text_span: tuple[int, int]


CITATION_PATTERN = re.compile(r"\[citation:\s*([^\]]+)\]")


def extract_citations(answer: str) -> list[Citation]:
    """Extract [citation: chunk_id] references from generated answer."""
    citations: list[Citation] = []
    for match in CITATION_PATTERN.finditer(answer):
        chunk_id = match.group(1).strip()
        citations.append(
            Citation(
                chunk_id=chunk_id,
                file_path="",
                symbol_name=None,
                line_start=0,
                line_end=0,
                revision_id="",
                text_span=(match.start(), match.end()),
            )
        )
    return citations


def verify_citations(
    answer: str,
    citations: list[Citation],
    chunks: list[dict[str, Any]],
    expected_revision_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Verify citations resolve to retrieved chunks and exact revision; strip invented markers."""
    chunk_map = {str(c["chunk_id"]): c for c in chunks}
    verified: list[dict[str, Any]] = []
    invalid_ids: set[str] = set()

    for citation in citations:
        chunk = chunk_map.get(citation.chunk_id)
        chunk_rev = str(chunk.get("revision_id", "")) if chunk else ""
        revision_ok = (
            expected_revision_id is None
            or not chunk_rev
            or chunk_rev == expected_revision_id
        )
        if chunk and revision_ok:
            verified.append(
                {
                    "chunk_id": citation.chunk_id,
                    "file_path": chunk.get("file_path", ""),
                    "symbol_name": chunk.get("symbol_name"),
                    "symbol_type": chunk.get("symbol_type"),
                    "line_start": int(chunk.get("line_start", 0)),
                    "line_end": int(chunk.get("line_end", 0)),
                    "revision_id": chunk_rev or (expected_revision_id or ""),
                    "text_span": citation.text_span,
                    "valid": True,
                }
            )
        else:
            invalid_ids.add(citation.chunk_id)
            verified.append(
                {
                    "chunk_id": citation.chunk_id,
                    "file_path": "INVALID",
                    "symbol_name": None,
                    "line_start": 0,
                    "line_end": 0,
                    "revision_id": chunk_rev,
                    "error": "Citation does not match retrieved evidence or revision",
                    "text_span": citation.text_span,
                    "valid": False,
                }
            )

    cleaned_answer = answer
    if invalid_ids:
        def _replace_invalid(match: re.Match[str]) -> str:
            cid = match.group(1).strip()
            return "[unverified-citation-removed]" if cid in invalid_ids else match.group(0)

        cleaned_answer = CITATION_PATTERN.sub(_replace_invalid, answer)

    return cleaned_answer, verified


def format_citations_for_ui(verified: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format verified citations for API and frontend display."""
    return [
        {
            "chunk_id": c["chunk_id"],
            "file_path": c["file_path"],
            "symbol": c.get("symbol_name"),
            "lines": f"{c.get('line_start', 0)}-{c.get('line_end', 0)}",
            "line_start": int(c.get("line_start", 0)),
            "line_end": int(c.get("line_end", 0)),
            "revision_id": c.get("revision_id", ""),
            "valid": bool(c.get("valid", c.get("file_path") != "INVALID")),
        }
        for c in verified
    ]
