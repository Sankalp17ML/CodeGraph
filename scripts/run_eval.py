"""Reproducible evaluation script comparing vector, BM25, linear, and RRF retrieval."""

import asyncio
import json
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from app.chunking import chunk_repository
from app.embeddings import create_embedding_provider
from app.evaluation import EvalCase, evaluate_retrieval_mode
from app.generation import MockLLMProvider, RAGPipeline
from app.indexing import Indexer
from app.retrieval import HybridRetriever, build_code_graph
from app.storage import Storage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = PROJECT_ROOT / "backend" / "data" / "fixtures" / "sample_repo"
GOLD_PATH = PROJECT_ROOT / "docs" / "evaluation" / "gold_queries.json"


async def main() -> None:
    raw_cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    cases = [EvalCase(**item) for item in raw_cases]

    provider = create_embedding_provider(
        "sentence_transformer",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        storage = Storage(db_path=tmp / "eval.db")
        storage.create_repository(
            {
                "id": "sample",
                "name": "sample_repo",
                "path": str(SAMPLE_REPO),
                "revision": "fixture-v1",
                "status": "discovered",
                "total_files": 9,
                "languages": {"python": 8, "markdown": 1},
            }
        )

        indexer = Indexer(
            repo_id="sample",
            revision_id="fixture-v1",
            repo_root=SAMPLE_REPO,
            embedding_provider=provider,
            index_path=tmp / "idx",
            storage=storage,
        )
        total_chunks = indexer.index_repository()
        chunks = chunk_repository(SAMPLE_REPO, "sample", "fixture-v1")
        graph = build_code_graph(chunks)

        retriever = HybridRetriever(
            repository_id="sample",
            storage=storage,
            faiss_index=indexer.index,
            embedding_provider=provider,
        )
        retriever.build_bm25_index(chunks)

        summaries = [
            evaluate_retrieval_mode(retriever, cases, k=5, mode="vector"),
            evaluate_retrieval_mode(retriever, cases, k=5, mode="bm25"),
            evaluate_retrieval_mode(retriever, cases, k=5, mode="hybrid", fusion="linear"),
            evaluate_retrieval_mode(retriever, cases, k=5, mode="hybrid", fusion="rrf"),
        ]

        # Answer quality checks (citation validity + abstention accuracy) using MockLLMProvider
        pipeline = RAGPipeline(
            repository_id="sample",
            storage=storage,
            index_path=tmp / "idx",
            retriever=retriever,
            graph=graph,
            llm_provider=MockLLMProvider(),
            revision_id="fixture-v1",
        )
        total_citations = 0
        valid_citations = 0
        abstention_hits = 0
        for case in cases:
            resp = await pipeline.query(case.question, k=5)
            total_citations += len(resp.citations)
            valid_citations += sum(1 for c in resp.citations if c["valid"])
            if resp.abstained == case.should_abstain:
                abstention_hits += 1

        report = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "embedding_model": provider.model_name,
            "device": "cpu",
            "fixture_repo": str(SAMPLE_REPO.relative_to(PROJECT_ROOT)),
            "total_chunks": total_chunks,
            "k": 5,
            "retrieval_comparisons": [s.to_dict() for s in summaries],
            "answer_checks": {
                "total_queries": len(cases),
                "abstention_accuracy": round(abstention_hits / len(cases), 4),
                "total_citations": total_citations,
                "valid_citations": valid_citations,
                "citation_correctness": (
                    round(valid_citations / total_citations, 4) if total_citations else 1.0
                ),
            },
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
