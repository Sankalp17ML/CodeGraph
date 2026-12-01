"""Tests for M11 evaluation metrics and benchmark pipeline."""

import json
from pathlib import Path

from app.chunking import chunk_repository
from app.embeddings import HashEmbeddingProvider
from app.evaluation import (
    EvalCase,
    evaluate_retrieval_mode,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.indexing import Indexer
from app.retrieval import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_REPO = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
GOLD_PATH = PROJECT_ROOT / "docs" / "evaluation" / "gold_queries.json"


def test_metric_functions_math() -> None:
    rels = [False, True, True, False]
    assert recall_at_k(rels, total_expected=4) == 0.5
    assert precision_at_k(rels) == 0.5
    assert reciprocal_rank(rels) == 0.5
    score = ndcg_at_k(rels, total_expected=2)
    assert 0.0 < score < 1.0


def test_gold_query_benchmark_runs_and_compares_modes(tmp_path: Path) -> None:
    raw = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    cases = [EvalCase(**item) for item in raw]

    provider = HashEmbeddingProvider(dimension=128)
    indexer = Indexer(
        repo_id="eval",
        revision_id="rev1",
        repo_root=SAMPLE_REPO,
        embedding_provider=provider,
        index_path=tmp_path / "idx",
    )
    indexer.index_repository()
    chunks = chunk_repository(SAMPLE_REPO, "eval", "rev1")
    retriever = HybridRetriever("eval", None, indexer.index, provider)
    retriever.build_bm25_index(chunks)

    vec = evaluate_retrieval_mode(retriever, cases, k=5, mode="vector")
    bm25 = evaluate_retrieval_mode(retriever, cases, k=5, mode="bm25")
    rrf = evaluate_retrieval_mode(retriever, cases, k=5, mode="hybrid", fusion="rrf")

    assert vec.total_queries == 7
    assert bm25.total_queries == 7
    assert rrf.total_queries == 7
    assert rrf.mean_recall > 0.5
    assert rrf.mean_mrr > 0.5
