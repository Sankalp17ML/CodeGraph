"""Main RAG pipeline: retrieve/orchestrate -> assemble context -> generate -> verify citations."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import get_settings
from ..embeddings import EmbeddingProvider
from ..retrieval import (
    CodeGraph,
    FusionMethod,
    HybridRetriever,
    RetrievalMode,
    RetrievalOrchestrator,
    build_code_graph_from_storage,
    create_hybrid_retriever,
)
from ..storage import Storage
from .citations import extract_citations, format_citations_for_ui, verify_citations
from .prompts import build_prompt
from .provider import BaseLLMProvider, GenerationConfig, create_llm_provider

logger = logging.getLogger(__name__)

_ABSTENTION_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "insufficient evidence",
    "not enough evidence",
)


@dataclass
class RAGResponse:
    """Response from RAG pipeline with provenance and diagnostics."""

    answer: str
    citations: list[dict[str, Any]]
    chunks_used: list[dict[str, Any]]
    query: str
    repository_id: str
    revision_id: str = ""
    abstained: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """RAG pipeline: retrieve -> rerank & expand graph -> assemble context -> generate -> verify."""

    def __init__(
        self,
        repository_id: str,
        storage: Storage,
        index_path: str | Path,
        retriever: HybridRetriever | None = None,
        graph: CodeGraph | None = None,
        orchestrator: RetrievalOrchestrator | None = None,
        llm_provider: BaseLLMProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        revision_id: str | None = None,
    ):
        self.repository_id = repository_id
        self.storage = storage
        self.revision_id = revision_id or self._lookup_revision(storage, repository_id)

        if retriever is not None:
            self.retriever = retriever
        else:
            if embedding_provider is None:
                raise ValueError("embedding_provider required if retriever not provided")
            self.retriever = create_hybrid_retriever(
                repository_id=repository_id,
                storage=storage,
                index_path=Path(index_path),
                embedding_provider=embedding_provider,
            )

        if graph is not None:
            self.graph = graph
        else:
            graph_file = Path(index_path).with_suffix(".graph.json")
            if graph_file.exists():
                self.graph = CodeGraph.load(graph_file)
            else:
                self.graph = build_code_graph_from_storage(storage, repository_id)

        self.orchestrator = orchestrator or RetrievalOrchestrator(
            retriever=self.retriever,
            graph=self.graph,
        )
        self.llm = llm_provider or create_llm_provider("mock")

    @staticmethod
    def _lookup_revision(storage: Storage, repository_id: str) -> str:
        repo = storage.get_repository(repository_id)
        return str(repo["revision"]) if repo else ""

    async def query(
        self,
        question: str,
        k: int = 10,
        alpha: float = 0.5,
        mode: RetrievalMode = "hybrid",
        fusion: FusionMethod = "rrf",
        expand_graph: bool = True,
        rerank: bool = True,
        max_context_tokens: int | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> RAGResponse:
        """Run end-to-end grounded RAG query."""
        settings = get_settings()
        budget = max_context_tokens or settings.max_context_tokens

        retrieval_output = self.orchestrator.retrieve(
            query=question,
            k=k,
            alpha=alpha,
            mode=mode,
            fusion=fusion,
            rerank=rerank,
            expand_graph=expand_graph,
            graph_max_hops=settings.graph_max_hops,
            graph_max_nodes=settings.graph_max_expansion_nodes,
        )

        if not retrieval_output.items:
            return RAGResponse(
                answer=(
                    "I don't have enough information in the retrieved repository context "
                    "to answer this question."
                ),
                citations=[],
                chunks_used=[],
                query=question,
                repository_id=self.repository_id,
                revision_id=self.revision_id,
                abstained=True,
                diagnostics=retrieval_output.diagnostics.to_dict(),
            )

        raw_chunks = [item.to_dict() for item in retrieval_output.items]
        system_prompt, user_prompt, included_chunks = build_prompt(
            question=question,
            chunks=raw_chunks,
            revision_id=self.revision_id or "unknown",
            max_context_tokens=budget,
        )

        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        answer = await self.llm.generate(full_prompt, generation_config)

        extracted = extract_citations(answer)
        verified_answer, verified_citations = verify_citations(
            answer,
            extracted,
            included_chunks,
            expected_revision_id=self.revision_id or None,
        )
        formatted_citations = format_citations_for_ui(verified_citations)

        lowered = verified_answer.lower()
        abstained = any(phrase in lowered for phrase in _ABSTENTION_PHRASES)

        return RAGResponse(
            answer=verified_answer,
            citations=formatted_citations,
            chunks_used=included_chunks,
            query=question,
            repository_id=self.repository_id,
            revision_id=self.revision_id,
            abstained=abstained,
            diagnostics={
                **retrieval_output.diagnostics.to_dict(),
                "llm_provider": self.llm.model_name,
                "context_chunks": len(included_chunks),
            },
        )


def create_rag_pipeline(
    repository_id: str,
    storage: Storage,
    index_path: str | Path,
    embedding_provider: EmbeddingProvider,
    llm_provider_type: str | None = None,
    **llm_kwargs: Any,
) -> RAGPipeline:
    """Factory to create RAG pipeline using explicit provider or settings defaults."""
    settings = get_settings()
    provider_type = llm_provider_type or settings.llm_provider

    if provider_type in ("openai", "openai_compatible", "ollama") and not llm_kwargs:
        llm_kwargs = {
            "model_name": settings.llm_model,
            "base_url": settings.llm_base_url,
            "api_key": settings.llm_api_key,
            "timeout_seconds": settings.llm_timeout_seconds,
        }

    llm = create_llm_provider(provider_type, **llm_kwargs)
    return RAGPipeline(
        repository_id=repository_id,
        storage=storage,
        index_path=index_path,
        embedding_provider=embedding_provider,
        llm_provider=llm,
    )
