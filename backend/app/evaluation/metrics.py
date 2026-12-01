"""Retrieval and answer-quality evaluation metrics for CodeGraph."""

import math
import time
from dataclasses import dataclass, field
from typing import Any

from ..retrieval import FusionMethod, HybridRetriever, RetrievalMode


@dataclass(frozen=True)
class EvalCase:
    """Single gold benchmark query with expected relevant files/symbols."""

    id: str
    category: str
    question: str
    expected_symbols: list[str] = field(default_factory=list)
    expected_files: list[str] = field(default_factory=list)
    should_abstain: bool = False


@dataclass
class EvalCaseResult:
    """Measured retrieval performance for a single query."""

    case_id: str
    category: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    latency_ms: float
    retrieved_targets: list[str]


@dataclass
class BenchmarkSummary:
    """Aggregated retrieval metrics across a query set."""

    mode: str
    fusion: str
    k: int
    total_queries: int
    mean_recall: float
    mean_precision: float
    mean_mrr: float
    mean_ndcg: float
    mean_latency_ms: float
    results: list[EvalCaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "fusion": self.fusion,
            "k": self.k,
            "total_queries": self.total_queries,
            "mean_recall": round(self.mean_recall, 4),
            "mean_precision": round(self.mean_precision, 4),
            "mean_mrr": round(self.mean_mrr, 4),
            "mean_ndcg": round(self.mean_ndcg, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
        }


def _target_key(file_path: str, symbol_name: str | None) -> str:
    return f"{file_path}::{symbol_name}" if symbol_name else file_path


def _is_relevant(meta: dict[str, Any], case: EvalCase) -> bool:
    file_path = str(meta.get("file_path", ""))
    symbol = str(meta.get("symbol_name") or "")
    if case.expected_symbols and symbol in case.expected_symbols:
        return True
    if (
        not case.expected_symbols
        and case.expected_files
        and any(file_path == f or file_path.endswith(f) for f in case.expected_files)
    ):
        return True
    return False


def recall_at_k(relevances: list[bool], total_expected: int) -> float:
    if total_expected <= 0:
        return 1.0
    hits = sum(1 for rel in relevances if rel)
    return min(1.0, hits / total_expected)


def precision_at_k(relevances: list[bool]) -> float:
    if not relevances:
        return 0.0
    return sum(1 for rel in relevances if rel) / len(relevances)


def reciprocal_rank(relevances: list[bool]) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(relevances: list[bool], total_expected: int) -> float:
    if total_expected <= 0:
        return 1.0
    dcg = sum((1.0 / math.log2(idx + 1)) for idx, rel in enumerate(relevances, start=1) if rel)
    ideal_hits = min(len(relevances), total_expected)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval_mode(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    k: int = 5,
    mode: RetrievalMode = "hybrid",
    fusion: FusionMethod = "rrf",
    alpha: float = 0.5,
) -> BenchmarkSummary:
    """Run all non-abstaining queries against one retrieval mode and aggregate metrics."""
    answerable = [c for c in cases if not c.should_abstain]
    case_results: list[EvalCaseResult] = []

    for case in answerable:
        t0 = time.perf_counter()
        raw = retriever.search(case.question, k=k, alpha=alpha, mode=mode, fusion=fusion)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Deduplicate matched expected items for Recall@k while keeping rank order
        relevances: list[bool] = []
        matched_keys: set[str] = set()
        unique_relevances: list[bool] = []
        targets: list[str] = []

        for _, _, meta in raw:
            rel = _is_relevant(meta, case)
            relevances.append(rel)
            targets.append(_target_key(str(meta.get("file_path", "")), meta.get("symbol_name")))
            key = str(meta.get("symbol_name") or meta.get("file_path") or "")
            if rel and key not in matched_keys:
                matched_keys.add(key)
                unique_relevances.append(True)
            else:
                unique_relevances.append(False)

        total_expected = max(1, len(case.expected_symbols) or len(case.expected_files))
        case_results.append(
            EvalCaseResult(
                case_id=case.id,
                category=case.category,
                recall_at_k=recall_at_k(unique_relevances, total_expected),
                precision_at_k=precision_at_k(relevances),
                mrr=reciprocal_rank(relevances),
                ndcg_at_k=ndcg_at_k(unique_relevances, total_expected),
                latency_ms=latency_ms,
                retrieved_targets=targets,
            )
        )

    n = max(1, len(case_results))
    return BenchmarkSummary(
        mode=mode,
        fusion=fusion if mode == "hybrid" else "-",
        k=k,
        total_queries=len(case_results),
        mean_recall=sum(r.recall_at_k for r in case_results) / n,
        mean_precision=sum(r.precision_at_k for r in case_results) / n,
        mean_mrr=sum(r.mrr for r in case_results) / n,
        mean_ndcg=sum(r.ndcg_at_k for r in case_results) / n,
        mean_latency_ms=sum(r.latency_ms for r in case_results) / n,
        results=case_results,
    )
