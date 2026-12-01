"""Lexical (BM25), semantic (FAISS), and hybrid retrieval with RRF and metadata filters."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from ..chunking import ChunkMetadata, ChunkType, CodeChunk
from ..embeddings import EmbeddingProvider
from ..indexing import FAISSIndex
from ..storage import Storage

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
        # Split snake_case and camelCase subparts for better lexical recall
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            camel_parts = _CAMEL_RE.sub(" ", snake_part).split()
            for part in camel_parts:
                p = part.lower()
                if p and p != lowered:
                    tokens.append(p)
    return tokens


@dataclass(frozen=True)
class SearchFilters:
    """Optional metadata filters applied to retrieval candidates."""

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
        if self.chunk_type and meta.chunk_type.value != self.chunk_type:
            return False
        return True


def chunk_to_dict(chunk: CodeChunk) -> dict[str, Any]:
    """Serialize a CodeChunk into retrieval result metadata."""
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


def _safe_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        import json

        try:
            parsed = json.loads(val)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _safe_json_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip():
        import json

        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def storage_rows_to_chunks(chunks_data: list[dict[str, Any]]) -> list[CodeChunk]:
    """Convert SQLite chunk rows back into typed CodeChunk instances."""
    chunks: list[CodeChunk] = []
    for c in chunks_data:
        metadata = ChunkMetadata(
            repository_id=c["repository_id"],
            revision_id=c["revision_id"],
            file_path=c["file_path"],
            language=c["language"],
            symbol_name=c.get("symbol_name"),
            symbol_type=c.get("symbol_type"),
            chunk_type=ChunkType(c["chunk_type"]),
            line_start=int(c["line_start"]),
            line_end=int(c["line_end"]),
            parent_chunk_id=c.get("parent_chunk_id"),
            parent_class=c.get("parent_class"),
            child_chunk_ids=_safe_json_list(c.get("child_chunk_ids")),
            import_edges=_safe_json_list(c.get("import_edges")),
            call_edges=_safe_json_list(c.get("call_edges")),
            docstring=c.get("docstring"),
            extra=_safe_json_dict(c.get("extra")),
        )
        chunks.append(CodeChunk(id=c["id"], content=c["content"], metadata=metadata))
    return chunks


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
        """Build BM25 index over chunk content + symbol/file header for exact name recall."""
        self._chunk_ids = [c.id for c in chunks]
        self._chunks_map = {c.id: c for c in chunks}
        if not chunks:
            self._bm25 = None
            return

        tokenized = [
            tokenize_code(
                f"{c.metadata.file_path} {c.metadata.symbol_name or ''} {c.content}"
            )
            for c in chunks
        ]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("Built BM25 index for %d chunks", len(chunks))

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
        """Search chunks using vector, bm25, or hybrid retrieval with optional filters."""
        if not self._chunk_ids:
            return []

        candidate_limit = max(k * 4, 30)

        if mode == "vector":
            vec_ranked = self._vector_search(query, candidate_limit, filters)
            return self._format_results(
                [(cid, score, {"vector_score": score, "vector_rank": idx + 1})
                 for idx, (cid, score) in enumerate(vec_ranked[:k])]
            )

        if mode == "bm25":
            bm25_ranked = self._bm25_search(query, candidate_limit, filters)
            return self._format_results(
                [(cid, score, {"bm25_score": score, "bm25_rank": idx + 1})
                 for idx, (cid, score) in enumerate(bm25_ranked[:k])]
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
        """Combine ranked lists via weighted Reciprocal Rank Fusion: w / (k + rank)."""
        vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_ranked)}
        vec_scores = dict(vec_ranked)
        bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_ranked)}
        bm25_scores = dict(bm25_ranked)

        all_ids = sorted(set(vec_ranks) | set(bm25_ranks))
        fused: list[tuple[str, float, dict[str, Any]]] = []
        for cid in all_ids:
            v_rank = vec_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            score = 0.0
            if v_rank is not None:
                score += alpha / (rrf_k + v_rank)
            if b_rank is not None:
                score += (1.0 - alpha) / (rrf_k + b_rank)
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
        """Min-max normalized linear combination baseline."""
        vec_scores = dict(vec_ranked)
        bm25_scores = dict(bm25_ranked)

        def _norm_map(scores: dict[str, float]) -> dict[str, float]:
            if not scores:
                return {}
            hi = max(scores.values())
            lo = min(scores.values())
            span = hi - lo
            if span <= 1e-12:
                return {k: 1.0 if hi > 0 else 0.0 for k in scores}
            return {k: (v - lo) / span for k, v in scores.items()}

        v_norm = _norm_map(vec_scores)
        b_norm = _norm_map(bm25_scores)

        all_ids = sorted(set(vec_scores) | set(bm25_scores))
        fused: list[tuple[str, float, dict[str, Any]]] = []
        for cid in all_ids:
            score = alpha * v_norm.get(cid, 0.0) + (1.0 - alpha) * b_norm.get(cid, 0.0)
            fused.append(
                (
                    cid,
                    score,
                    {
                        "fusion": "linear",
                        "vector_score": vec_scores.get(cid),
                        "bm25_score": bm25_scores.get(cid),
                    },
                )
            )
        fused.sort(key=lambda item: (-item[1], item[0]))
        return fused

    def _vector_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[tuple[str, float]]:
        """Semantic search over FAISS index."""
        if self.faiss_index.ntotal == 0:
            return []
        query_embedding = self.embedding_provider.embed_single(query)
        fetch_k = self.faiss_index.ntotal if filters else min(k, self.faiss_index.ntotal)
        distances, _, chunk_ids = self.faiss_index.search(query_embedding, fetch_k)

        results: list[tuple[str, float]] = []
        for i, chunk_id in enumerate(chunk_ids):
            if not chunk_id or i >= len(distances[0]):
                continue
            chunk = self._chunks_map.get(chunk_id)
            if filters and chunk and not filters.matches(chunk):
                continue
            if filters and chunk is None:
                continue
            results.append((chunk_id, float(distances[0][i])))
            if len(results) >= k:
                break
        return results

    def _bm25_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[tuple[str, float]]:
        """Lexical BM25 search over indexed chunks."""
        if self._bm25 is None or not self._chunk_ids:
            return []
        query_tokens = tokenize_code(query)
        if not query_tokens:
            return []
        raw_scores = self._bm25.get_scores(query_tokens)

        scored: list[tuple[str, float]] = []
        for idx, chunk_id in enumerate(self._chunk_ids):
            score = float(raw_scores[idx])
            if score <= 0.0:
                continue
            chunk = self._chunks_map.get(chunk_id)
            if filters and chunk and not filters.matches(chunk):
                continue
            scored.append((chunk_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def _format_results(
        self, items: list[tuple[str, float, dict[str, Any]]]
    ) -> list[tuple[str, float, dict[str, Any]]]:
        formatted: list[tuple[str, float, dict[str, Any]]] = []
        for chunk_id, score, diag in items:
            chunk = self._chunks_map.get(chunk_id)
            metadata = chunk_to_dict(chunk) if chunk else {}
            metadata["retrieval_signals"] = diag
            formatted.append((chunk_id, score, metadata))
        return formatted


def create_hybrid_retriever(
    repository_id: str,
    storage: Storage,
    index_path: Path,
    embedding_provider: EmbeddingProvider,
) -> HybridRetriever:
    """Factory to create hybrid retriever with loaded FAISS and BM25 indices."""
    faiss_index = FAISSIndex.load(
        index_path,
        expected_dimension=embedding_provider.dimension,
        expected_model_name=embedding_provider.model_name,
    )
    chunks_data = storage.get_chunks_by_repository(repository_id)
    chunks = storage_rows_to_chunks(chunks_data)

    retriever = HybridRetriever(
        repository_id=repository_id,
        storage=storage,
        faiss_index=faiss_index,
        embedding_provider=embedding_provider,
    )
    retriever.build_bm25_index(chunks)
    return retriever
