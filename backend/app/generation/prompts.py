"""Prompt templates and token-budgeted context assembly for CodeGraph RAG."""

from string import Template
from typing import Any

SYSTEM_PROMPT = """You are CodeGraph, an evidence-grounded codebase analyst.
Answer questions about the repository using ONLY the retrieved context chunks below.

RULES:
1. Distinguish confirmed facts in source code from any inferences.
2. Every factual claim MUST cite the exact chunk ID: [citation: CHUNK_ID].
3. If the context does not contain enough evidence, explicitly say:
   "I don't have enough information in the retrieved repository context to answer this."
4. Never fabricate file paths, symbol names, line numbers, or call/import edges.
5. Be concise, structured, and technically precise."""

USER_PROMPT_TEMPLATE = Template(
    """Repository Revision: $revision_id
Question: $question

Retrieved Context Chunks:
$context

Answer the question using only the context above and cite supporting chunk IDs."""
)

CHUNK_TEMPLATE = Template(
    """--- CHUNK $chunk_id ---
File: $file_path
Symbol: $symbol_name ($symbol_type)
Lines: $line_start-$line_end
Reason: $source_reason
Content:
$content
--- END CHUNK ---
"""
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token-count approximation (~4 chars per token)."""
    return max(1, len(text) // 4) if text else 0


def assemble_context(
    chunks: list[dict[str, Any]],
    max_context_tokens: int = 3500,
) -> tuple[str, list[dict[str, Any]]]:
    """Assemble deduplicated, token-budgeted context preserving provenance order."""
    context_parts: list[str] = []
    included: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    used_tokens = 0

    for i, chunk in enumerate(chunks):
        chunk_id = str(chunk.get("chunk_id") or f"chunk_{i}")
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)

        rendered = CHUNK_TEMPLATE.substitute(
            chunk_id=chunk_id,
            file_path=chunk.get("file_path", "unknown"),
            symbol_name=chunk.get("symbol_name") or "unknown",
            symbol_type=chunk.get("symbol_type") or chunk.get("chunk_type") or "unknown",
            line_start=chunk.get("line_start", 0),
            line_end=chunk.get("line_end", 0),
            source_reason=chunk.get("source_reason") or "retrieved",
            content=chunk.get("content", ""),
        )
        cost = estimate_tokens(rendered)
        if included and (used_tokens + cost) > max_context_tokens:
            break
        context_parts.append(rendered)
        included.append(chunk)
        used_tokens += cost

    return "\n".join(context_parts), included


def build_context(chunks: list[dict[str, Any]], max_context_tokens: int = 3500) -> str:
    """Build context string from retrieved chunks."""
    context, _ = assemble_context(chunks, max_context_tokens=max_context_tokens)
    return context


def build_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    revision_id: str = "unknown",
    max_context_tokens: int = 3500,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Build system prompt, user prompt, and the exact chunks that fit within budget."""
    context, included = assemble_context(chunks, max_context_tokens=max_context_tokens)
    user_prompt = USER_PROMPT_TEMPLATE.substitute(
        revision_id=revision_id,
        question=question,
        context=context,
    )
    return SYSTEM_PROMPT, user_prompt, included
