"""Retrieval orchestrator: hybrid search + optional reranking + bounded graph expansion."""

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .graph import CodeGraph
from .hybrid import (
    FusionMethod,
    HybridRetriever,
    RetrievalMode,
    SearchFilters,
    tokenize_code,
)


@dataclass
class RetrievedEvidence:
    """Structured evidence unit returned by retrieval orchestration."""

    chunk_id: str
    content: str
    file_path: str
    symbol_name: str | None
    symbol_type: str | None
    chunk_type: str
    line_start: int
    line_end: int
    revision_id: str
    score: float
    source_reason: str
    is_graph_expanded: bool = False
    hop: int = 0
    edge_type: str | None = None
    confidence: float = 1.0
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "chunk_type": self.chunk_type,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "revision_id": self.revision_id,
            "score": self.score,
            "source_reason": self.source_reason,
            "is_graph_expanded": self.is_graph_expanded,
            "hop": self.hop,
            "edge_type": self.edge_type,
            "confidence": self.confidence,
            "signals": self.signals,
        }


@dataclass
class RetrievalDiagnostics:
    """Timing and selection breakdown for retrieval transparency."""

    mode: str
    fusion: str
    reranked: bool
    graph_expanded: bool
    seed_count: int
    expanded_count: int
    total_returned: int
    retrieval_ms: float
    rerank_ms: float
    graph_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "fusion": self.fusion,
            "reranked": self.reranked,
            "graph_expanded": self.graph_expanded,
            "seed_count": self.seed_count,
            "expanded_count": self.expanded_count,
            "total_returned": self.total_returned,
            "retrieval_ms": round(self.retrieval_ms, 3),
            "rerank_ms": round(self.rerank_ms, 3),
            "graph_ms": round(self.graph_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class RetrievalOutput:
    """Full output of the retrieval orchestrator."""

    items: list[RetrievedEvidence]
    diagnostics: RetrievalDiagnostics


class Reranker(Protocol):
    """Replaceable candidate reranker interface."""

    def rerank(self, query: str, items: list[RetrievedEvidence]) -> list[RetrievedEvidence]:
        """Reorder retrieved candidates according to relevance to query."""
        ...


class LexicalOverlapReranker:
    """Lightweight CPU reranker boosting exact symbol, path, and token overlap."""

    def rerank(self, query: str, items: list[RetrievedEvidence]) -> list[RetrievedEvidence]:
        if not items:
            return items
        query_tokens = set(tokenize_code(query))
        if not query_tokens:
            return items

        rescored: list[RetrievedEvidence] = []
        max_base = max(item.score for item in items) or 1.0

        for item in items:
            base_norm = item.score / max_base if max_base > 0 else 0.0
            symbol_tokens = set(tokenize_code(item.symbol_name or ""))
            path_tokens = set(tokenize_code(item.file_path))
            body_tokens = set(tokenize_code(item.content))

            symbol_overlap = len(query_tokens & symbol_tokens) / len(query_tokens)
            path_overlap = len(query_tokens & path_tokens) / len(query_tokens)
            body_overlap = len(query_tokens & body_tokens) / len(query_tokens)

            rerank_score = (
                0.55 * base_norm
                + 0.25 * symbol_overlap
                + 0.10 * path_overlap
                + 0.10 * body_overlap
            )
            item.signals["base_score"] = round(item.score, 6)
            item.signals["rerank_score"] = round(rerank_score, 6)
            item.score = rerank_score
            item.source_reason = f"{item.source_reason} -> reranked({rerank_score:.3f})"
            rescored.append(item)

        rescored.sort(key=lambda item: (-item.score, item.chunk_id))
        return rescored


class RetrievalOrchestrator:
    """Coordinates hybrid search, deduplication, reranking, and bounded graph expansion."""

    def __init__(
        self,
        retriever: HybridRetriever,
        graph: CodeGraph | None = None,
        reranker: Reranker | None = None,
    ):
        self.retriever = retriever
        self.graph = graph
        self.reranker = reranker or LexicalOverlapReranker()

    def retrieve(
        self,
        query: str,
        k: int = 10,
        alpha: float = 0.5,
        mode: RetrievalMode = "hybrid",
        fusion: FusionMethod = "rrf",
        filters: SearchFilters | None = None,
        rerank: bool = True,
        expand_graph: bool = True,
        graph_max_hops: int = 1,
        graph_max_nodes: int = 4,
    ) -> RetrievalOutput:
        """Retrieve, optionally rerank, and expand context around top seed chunks."""
        t0 = time.perf_counter()

        raw_candidates = self.retriever.search(
            query=query,
            k=max(k * 2, k),
            alpha=alpha,
            mode=mode,
            fusion=fusion,
            filters=filters,
        )
        t_ret = time.perf_counter()

        items: list[RetrievedEvidence] = []
        seen_ids: set[str] = set()
        for cid, score, meta in raw_candidates:
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            signals = dict(meta.get("retrieval_signals", {}))
            reason = self._format_seed_reason(mode, fusion, score, signals)
            items.append(
                RetrievedEvidence(
                    chunk_id=cid,
                    content=meta.get("content", ""),
                    file_path=meta.get("file_path", ""),
                    symbol_name=meta.get("symbol_name"),
                    symbol_type=meta.get("symbol_type"),
                    chunk_type=meta.get("chunk_type", "fallback"),
                    line_start=int(meta.get("line_start", 0)),
                    line_end=int(meta.get("line_end", 0)),
                    revision_id=str(meta.get("revision_id", "")),
                    score=float(score),
                    source_reason=reason,
                    signals=signals,
                )
            )

        t_rerank_start = time.perf_counter()
        if rerank and self.reranker is not None and items:
            items = self.reranker.rerank(query, items)
        t_rerank_end = time.perf_counter()

        seeds = items[:k]

        t_graph_start = time.perf_counter()
        expanded_items: list[RetrievedEvidence] = []
        if expand_graph and self.graph is not None and seeds:
            # Expand from the top 3 strongest seeds to avoid blowing up context
            seed_ids = [s.chunk_id for s in seeds[:3]]
            seed_symbols = {
                s.chunk_id: (s.symbol_name or s.file_path) for s in seeds[:3]
            }
            neighbors = self.graph.expand_bounded(
                seed_ids=seed_ids,
                max_hops=graph_max_hops,
                max_nodes=graph_max_nodes,
                edge_types={"CALLS", "INHERITS", "IMPORTS", "CONTAINS", "TESTS"},
            )
            for neighbor in neighbors:
                if neighbor.chunk_id in seen_ids or neighbor.chunk_id not in self.graph.graph:
                    continue
                node_data = self.graph.graph.nodes[neighbor.chunk_id]
                # Fetch revision from retriever chunk map if available
                chunk_obj = self.retriever._chunks_map.get(neighbor.chunk_id)
                revision_id = chunk_obj.metadata.revision_id if chunk_obj else ""
                if filters and chunk_obj and not filters.matches(chunk_obj):
                    continue
                seen_ids.add(neighbor.chunk_id)
                via_label = seed_symbols.get(neighbor.via_node_id, neighbor.via_node_id)
                expanded_items.append(
                    RetrievedEvidence(
                        chunk_id=neighbor.chunk_id,
                        content=str(node_data.get("content", "")),
                        file_path=str(node_data.get("file_path", "")),
                        symbol_name=node_data.get("symbol_name"),
                        symbol_type=node_data.get("symbol_type"),
                        chunk_type=str(node_data.get("chunk_type", "fallback")),
                        line_start=int(node_data.get("line_start", 0)),
                        line_end=int(node_data.get("line_end", 0)),
                        revision_id=revision_id,
                        score=round(0.35 * neighbor.confidence / max(1, neighbor.hop), 4),
                        source_reason=(
                            f"graph_expansion(hop={neighbor.hop}, "
                            f"via={neighbor.edge_type} from {via_label})"
                        ),
                        is_graph_expanded=True,
                        hop=neighbor.hop,
                        edge_type=neighbor.edge_type,
                        confidence=neighbor.confidence,
                        signals={
                            "via_node_id": neighbor.via_node_id,
                            "provenance": neighbor.provenance,
                        },
                    )
                )
        t_graph_end = time.perf_counter()

        combined = seeds + expanded_items
        diagnostics = RetrievalDiagnostics(
            mode=mode,
            fusion=fusion,
            reranked=rerank and self.reranker is not None,
            graph_expanded=expand_graph and self.graph is not None and bool(expanded_items),
            seed_count=len(seeds),
            expanded_count=len(expanded_items),
            total_returned=len(combined),
            retrieval_ms=(t_ret - t0) * 1000.0,
            rerank_ms=(t_rerank_end - t_rerank_start) * 1000.0,
            graph_ms=(t_graph_end - t_graph_start) * 1000.0,
            total_ms=(t_graph_end - t0) * 1000.0,
        )
        return RetrievalOutput(items=combined, diagnostics=diagnostics)

    @staticmethod
    def _format_seed_reason(
        mode: str, fusion: str, score: float, signals: dict[str, Any]
    ) -> str:
        if mode == "vector":
            return f"vector(score={score:.3f}, rank={signals.get('vector_rank')})"
        if mode == "bm25":
            return f"bm25(score={score:.3f}, rank={signals.get('bm25_rank')})"
        return (
            f"hybrid({fusion}={score:.4f}, "
            f"vec_rank={signals.get('vector_rank')}, "
            f"bm25_rank={signals.get('bm25_rank')})"
        )
