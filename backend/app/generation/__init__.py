"""Generation package for CodeGraph."""

from .citations import Citation, extract_citations, format_citations_for_ui, verify_citations
from .openai_provider import OpenAICompatibleProvider
from .prompts import (
    SYSTEM_PROMPT,
    assemble_context,
    build_context,
    build_prompt,
    estimate_tokens,
)
from .provider import (
    BaseLLMProvider,
    GenerationConfig,
    LLMProvider,
    MockLLMProvider,
    create_llm_provider,
)
from .rag import RAGPipeline, RAGResponse, create_rag_pipeline

__all__ = [
    "BaseLLMProvider",
    "Citation",
    "GenerationConfig",
    "LLMProvider",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
    "RAGPipeline",
    "RAGResponse",
    "SYSTEM_PROMPT",
    "assemble_context",
    "build_context",
    "build_prompt",
    "create_llm_provider",
    "create_rag_pipeline",
    "estimate_tokens",
    "extract_citations",
    "format_citations_for_ui",
    "verify_citations",
]
