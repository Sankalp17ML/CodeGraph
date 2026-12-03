"""Hybrid retrieval (BM25 + FAISS RRF/linear), reranking, graph expansion, and metrics."""

import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from rank_bm25 import BM25Okapi

from chunker import CodeChunk
from database import Storage
from embeddings import EmbeddingProvider
from graph import CodeGraph, storage_rows_to_chunks
from vector_store import FAISSIndex

logger = logging.getLogger(__name__)
_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"(?<!^)(?=[A-Z])")

RetrievalMode = Literal["hybrid", "vector", "bm25"]
FusionMethod = Literal["rrf", "linear"]


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer preserving exact identifiers alongside snake/camel sub-tokens."""
    tokens: list[str] = []
    for raw in _SPLIT_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            for part in _CAMEL_RE.sub(" ", snake_part).split():
                p = part.lower()
                if p and p != lowered:
                    tokens.append(p)
    return tokens


@dataclass(frozen=True)
class SearchFilters:
    repository_id: str | None = None
    revision_id: str | None = None
    path_prefix: str | None = None
    language: str | None = None
    symbol_type: str | None = None
    chunk_type: str | None = None

    def matches(self, chunk: CodeChunk) -> bool:
        meta = chunk.metadata
        if self.repository_id and meta.repository_id != self.repository_id:
            return False
        if self.revision_id and meta.revision_id != self.revision_id:
            return False
        if self.path_prefix and not meta.file_path.startswith(self.path_prefix):
            return False
        if self.language and meta.language != self.language:
            return False
        if self.symbol_type and meta.symbol_type != self.symbol_type:
            return False
        return not (self.chunk_type and meta.chunk_type.value != self.chunk_type)


def chunk_to_dict(chunk: CodeChunk) -> dict[str, Any]:
    return {
        "content": chunk.content,
        "repository_id": chunk.metadata.repository_id,
        "revision_id": chunk.metadata.revision_id,
        "file_path": chunk.metadata.file_path,
        "language": chunk.metadata.language,
        "symbol_name": chunk.metadata.symbol_name,
        "symbol_type": chunk.metadata.symbol_type,
        "chunk_type": chunk.metadata.chunk_type.value,
        "line_start": chunk.metadata.line_start,
        "line_end": chunk.metadata.line_end,
        "docstring": chunk.metadata.docstring,
    }


class HybridRetriever:
    """Retriever supporting vector-only, BM25-only, and hybrid RRF/linear fusion."""

    def __init__(
        self,
        repository_id: str,
        storage: Storage | None,
        faiss_index: FAISSIndex,
        embedding_provider: EmbeddingProvider,
    ):
        self.repository_id = repository_id
        self.storage = storage
        self.faiss_index = faiss_index
        self.embedding_provider = embedding_provider
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._chunks_map: dict[str, CodeChunk] = {}

    def build_bm25_index(self, chunks: list[CodeChunk]) -> None:
        self._chunk_ids = [c.id for c in chunks]
        self._chunks_map = {c.id: c for c in chunks}
        if not chunks:
            self._bm25 = None
            return
        tokenized = [
            tokenize_code(f"{c.metadata.file_path} {c.metadata.symbol_name or ''} {c.content}")
            for c in chunks
        ]
        self._bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        k: int = 10,
        alpha: float = 0.5,
        mode: RetrievalMode = "hybrid",
        fusion: FusionMethod = "rrf",
        rrf_k: int = 60,
        filters: SearchFilters | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        if not self._chunk_ids:
            return []

        candidate_limit = max(k * 4, 30)
        if mode == "vector":
            vec_ranked = self._vector_search(query, candidate_limit, filters)
            return self._format_results(
                [
                    (cid, score, {"vector_score": score, "vector_rank": idx + 1})
                    for idx, (cid, score) in enumerate(vec_ranked[:k])
                ]
            )
        if mode == "bm25":
            bm25_ranked = self._bm25_search(query, candidate_limit, filters)
            return self._format_results(
                [
                    (cid, score, {"bm25_score": score, "bm25_rank": idx + 1})
                    for idx, (cid, score) in enumerate(bm25_ranked[:k])
                ]
            )

        vec_ranked = self._vector_search(query, candidate_limit, filters)
        bm25_ranked = self._bm25_search(query, candidate_limit, filters)
        if fusion == "rrf":
            fused = self._fuse_rrf(vec_ranked, bm25_ranked, alpha=alpha, rrf_k=rrf_k)
        elif fusion == "linear":
            fused = self._fuse_linear(vec_ranked, bm25_ranked, alpha=alpha)
        else:
            raise ValueError(f"Unknown fusion method: {fusion}")
        return self._format_results(fused[:k])

    def _fuse_rrf(
        self,
        vec_ranked: list[tuple[str, float]],
        bm25_ranked: list[tuple[str, float]],
        alpha: float,
        rrf_k: int,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_ranked)}
        vec_scores = dict(vec_ranked)
        bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_ranked)}
        bm25_scores = dict(bm25_ranked)

        fused: list[tuple[str, float, dict[str, Any]]] = []
        for cid in sorted(set(vec_ranks) | set(bm25_ranks)):
            v_rank = vec_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            score = (alpha / (rrf_k + v_rank) if v_rank else 0.0) + (
                (1.0 - alpha) / (rrf_k + b_rank) if b_rank else 0.0
            )
            fused.append(
                (
                    cid,
                    score,
                    {
                        "fusion": "rrf",
                        "vector_rank": v_rank,
                        "bm25_rank": b_rank,
                        "vector_score": vec_scores.get(cid),
                        "bm25_score": bm25_scores.get(cid),
                    },
                )
            )
        fused.sort(key=lambda item: (-item[1], item[0]))
        return fused

    def _fuse_linear(
        self,
        vec_ranked: list[tuple[str, float]],
        bm25_ranked: list[tuple[str, float]],
        alpha: float,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        vec_scores = dict(vec_ranked)
        bm25_scores = dict(bm25_ranked)

        def _norm(scores: dict[str, float]) -> dict[str, float]:
            if not scores:
                return {}
            hi, lo = max(scores.values()), min(scores.values())
            span = hi - lo
            if span <= 1e-12:
                return {k: 1.0 if hi > 0 else 0.0 for k in scores}
            return {k: (v - lo) / span for k, v in scores.items()}

        v_norm, b_norm = _norm(vec_scores), _norm(bm25_scores)
        fused: list[tuple[str, float, dict[str, Any]]] = [
            (
                cid,
                alpha * v_norm.get(cid, 0.0) + (1.0 - alpha) * b_norm.get(cid, 0.0),
                {
                    "fusion": "linear",
                    "vector_score": vec_scores.get(cid),
                    "bm25_score": bm25_scores.get(cid),
                },
            )
            for cid in sorted(set(vec_scores) | set(bm25_scores))
        ]
        fused.sort(key=lambda item: (-item[1], item[0]))
        return fused

    def _vector_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[tuple[str, float]]:
        if self.faiss_index.ntotal == 0:
            return []
        query_embedding = self.embedding_provider.embed_single(query)
        fetch_k = self.faiss_index.ntotal if filters else min(k, self.faiss_index.ntotal)
        distances, _, chunk_ids = self.faiss_index.search(query_embedding, fetch_k)
        results: list[tuple[str, float]] = []
        for i, cid in enumerate(chunk_ids):
            if not cid or i >= len(distances[0]):
                continue
            chunk = self._chunks_map.get(cid)
            if filters and (chunk is None or not filters.matches(chunk)):
                continue
            results.append((cid, float(distances[0][i])))
            if len(results) >= k:
                break
        return results

    def _bm25_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._chunk_ids:
            return []
        query_tokens = tokenize_code(query)
        if not query_tokens:
            return []
        raw_scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[str, float]] = []
        for idx, cid in enumerate(self._chunk_ids):
            score = float(raw_scores[idx])
            if score <= 0.0:
                continue
            chunk = self._chunks_map.get(cid)
            if filters and chunk and not filters.matches(chunk):
                continue
            scored.append((cid, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def _format_results(
        self, items: list[tuple[str, float, dict[str, Any]]]
    ) -> list[tuple[str, float, dict[str, Any]]]:
        formatted: list[tuple[str, float, dict[str, Any]]] = []
        for cid, score, diag in items:
            chunk = self._chunks_map.get(cid)
            meta = chunk_to_dict(chunk) if chunk else {}
            meta["retrieval_signals"] = diag
            formatted.append((cid, score, meta))
        return formatted


def create_hybrid_retriever(
    repository_id: str,
    storage: Storage,
    index_path: Path,
    embedding_provider: EmbeddingProvider,
) -> HybridRetriever:
    faiss_index = FAISSIndex.load(
        index_path,
        expected_dimension=embedding_provider.dimension,
        expected_model_name=embedding_provider.model_name,
    )
    chunks = storage_rows_to_chunks(storage.get_chunks_by_repository(repository_id))
    retriever = HybridRetriever(repository_id, storage, faiss_index, embedding_provider)
    retriever.build_bm25_index(chunks)
    return retriever


@dataclass
class RetrievedEvidence:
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
    items: list[RetrievedEvidence]
    diagnostics: RetrievalDiagnostics


class Reranker(Protocol):
    def rerank(self, query: str, items: list[RetrievedEvidence]) -> list[RetrievedEvidence]: ...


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
            sym_ov = len(query_tokens & set(tokenize_code(item.symbol_name or ""))) / len(query_tokens)
            path_ov = len(query_tokens & set(tokenize_code(item.file_path))) / len(query_tokens)
            body_ov = len(query_tokens & set(tokenize_code(item.content))) / len(query_tokens)
            rerank_score = 0.55 * base_norm + 0.25 * sym_ov + 0.10 * path_ov + 0.10 * body_ov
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
        t0 = time.perf_counter()
        raw_candidates = self.retriever.search(
            query=query, k=max(k * 2, k), alpha=alpha, mode=mode, fusion=fusion, filters=filters
        )
        t_ret = time.perf_counter()

        items: list[RetrievedEvidence] = []
        seen_ids: set[str] = set()
        for cid, score, meta in raw_candidates:
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            signals = dict(meta.get("retrieval_signals", {}))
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
                    source_reason=self._format_seed_reason(mode, fusion, score, signals),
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
            seed_ids = [s.chunk_id for s in seeds[:3]]
            seed_labels = {s.chunk_id: (s.symbol_name or s.file_path) for s in seeds[:3]}
            for neighbor in self.graph.expand_bounded(
                seed_ids=seed_ids,
                max_hops=graph_max_hops,
                max_nodes=graph_max_nodes,
                edge_types={"CALLS", "INHERITS", "IMPORTS", "CONTAINS", "TESTS"},
            ):
                if neighbor.chunk_id in seen_ids or neighbor.chunk_id not in self.graph.graph:
                    continue
                node_data = self.graph.graph.nodes[neighbor.chunk_id]
                chunk_obj = self.retriever._chunks_map.get(neighbor.chunk_id)
                if filters and chunk_obj and not filters.matches(chunk_obj):
                    continue
                seen_ids.add(neighbor.chunk_id)
                via_label = seed_labels.get(neighbor.via_node_id, neighbor.via_node_id)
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
                        revision_id=chunk_obj.metadata.revision_id if chunk_obj else "",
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
        return RetrievalOutput(
            items=combined,
            diagnostics=RetrievalDiagnostics(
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
            ),
        )

    @staticmethod
    def _format_seed_reason(mode: str, fusion: str, score: float, signals: dict[str, Any]) -> str:
        if mode == "vector":
            return f"vector(score={score:.3f}, rank={signals.get('vector_rank')})"
        if mode == "bm25":
            return f"bm25(score={score:.3f}, rank={signals.get('bm25_rank')})"
        return (
            f"hybrid({fusion}={score:.4f}, "
            f"vec_rank={signals.get('vector_rank')}, "
            f"bm25_rank={signals.get('bm25_rank')})"
        )


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_symbols: list[str] = field(default_factory=list)
    expected_files: list[str] = field(default_factory=list)
    should_abstain: bool = False


def recall_at_k(relevances: list[bool], total_expected: int) -> float:
    return 1.0 if total_expected <= 0 else min(1.0, sum(1 for r in relevances if r) / total_expected)


def precision_at_k(relevances: list[bool]) -> float:
    return sum(1 for r in relevances if r) / len(relevances) if relevances else 0.0


def reciprocal_rank(relevances: list[bool]) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(relevances: list[bool], total_expected: int) -> float:
    if total_expected <= 0:
        return 1.0
    dcg = sum((1.0 / math.log2(idx + 1)) for idx, rel in enumerate(relevances, start=1) if rel)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, min(len(relevances), total_expected) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval_mode(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    k: int = 5,
    mode: RetrievalMode = "hybrid",
    fusion: FusionMethod = "rrf",
    alpha: float = 0.5,
) -> dict[str, Any]:
    answerable = [c for c in cases if not c.should_abstain]
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []

    for case in answerable:
        t0 = time.perf_counter()
        raw = retriever.search(case.question, k=k, alpha=alpha, mode=mode, fusion=fusion)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        rels: list[bool] = []
        unique_rels: list[bool] = []
        seen: set[str] = set()
        for _, _, meta in raw:
            fp = str(meta.get("file_path", ""))
            sym = str(meta.get("symbol_name") or "")
            rel = (bool(case.expected_symbols) and sym in case.expected_symbols) or (
                not case.expected_symbols
                and bool(case.expected_files)
                and any(fp == f or fp.endswith(f) for f in case.expected_files)
            )
            rels.append(rel)
            key = sym or fp
            if rel and key not in seen:
                seen.add(key)
                unique_rels.append(True)
            else:
                unique_rels.append(False)

        total_expected = max(1, len(case.expected_symbols) or len(case.expected_files))
        recalls.append(recall_at_k(unique_rels, total_expected))
        precisions.append(precision_at_k(rels))
        mrrs.append(reciprocal_rank(rels))
        ndcgs.append(ndcg_at_k(unique_rels, total_expected))

    n = max(1, len(answerable))
    return {
        "mode": mode,
        "fusion": fusion if mode == "hybrid" else "-",
        "k": k,
        "total_queries": len(answerable),
        "mean_recall": round(sum(recalls) / n, 4),
        "mean_precision": round(sum(precisions) / n, 4),
        "mean_mrr": round(sum(mrrs) / n, 4),
        "mean_ndcg": round(sum(ndcgs) / n, 4),
        "mean_latency_ms": round(sum(latencies) / n, 2),
    }
