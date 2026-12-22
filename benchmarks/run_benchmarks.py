"""Reproducible benchmark suite for CodeGraph retrieval, grounding, performance, and scale."""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import get_settings  # noqa: E402
from database import Storage  # noqa: E402
from embeddings import create_embedding_provider  # noqa: E402
from generator import CITATION_PATTERN, RAGPipeline, create_llm_provider  # noqa: E402
from graph import CodeGraph, build_code_graph_from_storage  # noqa: E402
from ingestion import build_inventory  # noqa: E402
from retrieval import (  # noqa: E402
    EvalCase,
    HybridRetriever,
    RetrievalOrchestrator,
    create_hybrid_retriever,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from vector_store import Indexer  # noqa: E402


def _rss_mb() -> float:
    """Return current process RSS in MiB from /proc/self/status when available."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def load_eval_cases(dataset_path: Path) -> list[EvalCase]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            id=item["id"],
            category=item["category"],
            question=item["question"],
            expected_symbols=item.get("expected_symbols", []),
            expected_files=item.get("expected_files", []),
            should_abstain=bool(item.get("should_abstain", False)),
        )
        for item in raw
    ]


def _score_items(case: EvalCase, items: list[tuple[str, str]]) -> dict[str, float]:
    """Score retrieved (file_path, symbol_name) items for a single EvalCase."""
    rels: list[bool] = []
    unique_rels: list[bool] = []
    seen: set[str] = set()

    for fp, sym in items:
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
    return {
        "recall": recall_at_k(unique_rels, total_expected),
        "precision": precision_at_k(rels),
        "mrr": reciprocal_rank(rels),
        "ndcg": ndcg_at_k(unique_rels, total_expected),
    }


def evaluate_retrieval_variants(
    retriever: HybridRetriever,
    graph: CodeGraph,
    cases: list[EvalCase],
) -> dict[str, Any]:
    answerable = [c for c in cases if not c.should_abstain]
    orchestrator = RetrievalOrchestrator(retriever=retriever, graph=graph)

    # Warm up embedding model & FAISS/BM25 caches
    _ = orchestrator.retrieve("warmup query", k=5, mode="hybrid", rerank=True, expand_graph=True)

    configs: list[dict[str, Any]] = [
        {"name": "vector_k5", "kind": "retriever", "mode": "vector", "k": 5},
        {"name": "bm25_k5", "kind": "retriever", "mode": "bm25", "k": 5},
        {"name": "hybrid_rrf_k5", "kind": "retriever", "mode": "hybrid", "fusion": "rrf", "k": 5},
        {"name": "hybrid_rrf_rerank_k5", "kind": "orchestrator", "mode": "hybrid", "fusion": "rrf", "k": 5, "rerank": True, "expand_graph": False, "cutoff": 5},
        {"name": "vector_k10", "kind": "retriever", "mode": "vector", "k": 10},
        {"name": "bm25_k10", "kind": "retriever", "mode": "bm25", "k": 10},
        {"name": "hybrid_rrf_k10", "kind": "retriever", "mode": "hybrid", "fusion": "rrf", "k": 10},
        {"name": "hybrid_rrf_rerank_k10", "kind": "orchestrator", "mode": "hybrid", "fusion": "rrf", "k": 10, "rerank": True, "expand_graph": False, "cutoff": 10},
        {"name": "hybrid_rrf_rerank_graph_k5_at10", "kind": "orchestrator", "mode": "hybrid", "fusion": "rrf", "k": 5, "rerank": True, "expand_graph": True, "graph_max_hops": 2, "graph_max_nodes": 12, "cutoff": 10},
        {"name": "hybrid_rrf_rerank_graph_k10_full", "kind": "orchestrator", "mode": "hybrid", "fusion": "rrf", "k": 10, "rerank": True, "expand_graph": True, "graph_max_hops": 2, "graph_max_nodes": 12, "cutoff": None},
    ]

    summary: dict[str, Any] = {}
    for cfg in configs:
        recalls: list[float] = []
        precisions: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []

        for case in answerable:
            t0 = time.perf_counter()
            if cfg["kind"] == "retriever":
                raw = retriever.search(
                    case.question,
                    k=cfg["k"],
                    alpha=0.5,
                    mode=cfg["mode"],
                    fusion=cfg.get("fusion", "rrf"),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pairs = [
                    (str(meta.get("file_path", "")), str(meta.get("symbol_name") or ""))
                    for _, _, meta in raw
                ]
            else:
                out = orchestrator.retrieve(
                    query=case.question,
                    k=cfg["k"],
                    alpha=0.5,
                    mode=cfg["mode"],
                    fusion=cfg["fusion"],
                    rerank=cfg["rerank"],
                    expand_graph=cfg["expand_graph"],
                    graph_max_hops=cfg.get("graph_max_hops", 2),
                    graph_max_nodes=cfg.get("graph_max_nodes", 12),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                items = out.items[: cfg["cutoff"]] if cfg["cutoff"] else out.items
                pairs = [(it.file_path, str(it.symbol_name or "")) for it in items]

            latencies.append(elapsed_ms)
            metrics = _score_items(case, pairs)
            recalls.append(metrics["recall"])
            precisions.append(metrics["precision"])
            mrrs.append(metrics["mrr"])
            ndcgs.append(metrics["ndcg"])

        n = len(answerable)
        summary[cfg["name"]] = {
            "total_queries": n,
            "mean_recall": round(sum(recalls) / n, 4),
            "mean_precision": round(sum(precisions) / n, 4),
            "mean_mrr": round(sum(mrrs) / n, 4),
            "mean_ndcg": round(sum(ndcgs) / n, 4),
            "latency_p50_ms": round(_percentile(latencies, 50), 2),
            "latency_p95_ms": round(_percentile(latencies, 95), 2),
            "latency_mean_ms": round(sum(latencies) / n, 2),
        }

    return summary


def benchmark_indexing_speed(embedding_provider: Any) -> dict[str, Any]:
    """Measure CPU indexing throughput on a fresh temporary copy of the repository."""
    with tempfile.TemporaryDirectory(prefix="codegraph_bench_") as tmpdir:
        tmp_path = Path(tmpdir)
        storage = Storage(db_path=tmp_path / "bench.db")
        repo_id = "bench_cg"
        inventory = build_inventory(PROJECT_ROOT)
        storage.create_repository(
            {
                "id": repo_id,
                "name": "codegraph",
                "path": str(PROJECT_ROOT),
                "revision": "bench",
                "status": "discovered",
                "total_files": inventory.total_files,
                "ignored_files_count": inventory.ignored_files_count,
                "languages": inventory.languages,
                "source_type": "local",
            }
        )
        index_base = tmp_path / repo_id
        t0 = time.perf_counter()
        indexer = Indexer(
            repo_id=repo_id,
            revision_id="bench",
            repo_root=PROJECT_ROOT,
            embedding_provider=embedding_provider,
            index_path=index_base,
            storage=storage,
        )
        total_chunks = indexer.index_repository()
        t_index = time.perf_counter()
        graph = build_code_graph_from_storage(storage, repo_id)
        graph.save(index_base.with_suffix(".graph.json"))
        t_end = time.perf_counter()

        embed_index_sec = t_index - t0
        total_sec = t_end - t0
        return {
            "files_indexed": inventory.total_files,
            "chunks_indexed": total_chunks,
            "graph_nodes": graph.graph.number_of_nodes(),
            "graph_edges": graph.graph.number_of_edges(),
            "embed_and_faiss_sec": round(embed_index_sec, 3),
            "total_with_graph_sec": round(total_sec, 3),
            "files_per_sec_total": round(inventory.total_files / total_sec, 2),
            "chunks_per_sec_total": round(total_chunks / total_sec, 2),
            "chunks_per_sec_embed_faiss": round(total_chunks / embed_index_sec, 2),
        }


def collect_scale_stats(storage: Storage, indexes_dir: Path) -> dict[str, Any]:
    repos = storage.list_repositories()
    real_repos = []
    for r in repos:
        if r["status"] != "indexed" or r["name"] == "sample-repo":
            continue
        rid = r["id"]
        meta_path = indexes_dir / f"{rid}.meta.json"
        graph_path = indexes_dir / f"{rid}.graph.json"
        faiss_path = indexes_dir / f"{rid}.faiss"
        pkl_path = indexes_dir / f"{rid}.ids.pkl"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        g = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}
        disk_bytes = sum(
            p.stat().st_size for p in (faiss_path, graph_path, pkl_path, meta_path) if p.exists()
        )
        real_repos.append(
            {
                "id": rid,
                "name": r["name"],
                "files": int(r["total_files"]),
                "chunks_db": len(storage.get_chunks_by_repository(rid)),
                "chunks_meta": int(meta.get("chunk_count", 0)),
                "graph_nodes": len(g.get("nodes", [])),
                "graph_edges": len(g.get("edges", [])),
                "index_disk_kb": round(disk_bytes / 1024.0, 1),
                "faiss_kb": round(faiss_path.stat().st_size / 1024.0, 1) if faiss_path.exists() else 0.0,
                "graph_kb": round(graph_path.stat().st_size / 1024.0, 1) if graph_path.exists() else 0.0,
            }
        )
    return {
        "indexed_repos_count": len(real_repos),
        "total_files": sum(r["files"] for r in real_repos),
        "total_chunks_meta": sum(r["chunks_meta"] for r in real_repos),
        "total_chunks_db": sum(r["chunks_db"] for r in real_repos),
        "total_graph_nodes": sum(r["graph_nodes"] for r in real_repos),
        "total_graph_edges": sum(r["graph_edges"] for r in real_repos),
        "total_index_disk_mb": round(sum(r["index_disk_kb"] for r in real_repos) / 1024.0, 2),
        "repos": real_repos,
    }


async def benchmark_llm_grounding(
    storage: Storage,
    repo_id: str,
    retriever: HybridRetriever,
    graph: CodeGraph,
    cases: list[EvalCase],
    concurrency: int = 4,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    cfg = get_settings()
    llm = create_llm_provider(
        cfg.llm_provider,
        model_name=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        timeout_seconds=timeout_seconds,
    )
    pipeline = RAGPipeline(
        repository_id=repo_id,
        storage=storage,
        index_path=cfg.resolved_indexes_dir / repo_id,
        retriever=retriever,
        graph=graph,
        llm_provider=llm,
    )

    e2e_latencies: list[float] = []
    retrieval_latencies: list[float] = []
    llm_latencies: list[float] = []

    total_citations_emitted = 0
    valid_citations_emitted = 0
    invalid_citations_emitted = 0
    remaining_citations_post = 0
    remaining_invalid_post = 0
    responses_with_invalid_pre = 0
    responses_with_citations = 0

    answerable_total = 0
    answerable_abstained = 0
    abstention_total = 0
    abstention_correct = 0
    errors: list[dict[str, str]] = []
    per_case: list[dict[str, Any]] = []

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(idx: int, case: EvalCase) -> tuple[int, EvalCase, float, Any, str | None]:
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await pipeline.query(
                    question=case.question,
                    k=10,
                    alpha=0.5,
                    mode="hybrid",
                    fusion="rrf",
                    expand_graph=True,
                    rerank=True,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return idx, case, elapsed_ms, resp, None
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return idx, case, elapsed_ms, None, f"{type(exc).__name__}: {exc}"

    tasks = [_run_one(idx, case) for idx, case in enumerate(cases, start=1)]
    for fut in asyncio.as_completed(tasks):
        idx, case, e2e_ms, resp, err = await fut
        if err is not None or resp is None:
            print(f"[{idx}/{len(cases)}] {case.id} ERROR ({e2e_ms:.0f}ms): {err}", flush=True)
            errors.append({"id": case.id, "error": err or "Unknown error"})
            continue

        ret_ms = float(resp.diagnostics.get("total_ms", 0.0))
        llm_ms = max(0.0, e2e_ms - ret_ms)

        e2e_latencies.append(e2e_ms)
        retrieval_latencies.append(ret_ms)
        llm_latencies.append(llm_ms)

        emitted = resp.citations
        n_emitted = len(emitted)
        n_valid = sum(1 for c in emitted if c.get("valid"))
        n_invalid = n_emitted - n_valid

        total_citations_emitted += n_emitted
        valid_citations_emitted += n_valid
        invalid_citations_emitted += n_invalid
        if n_emitted > 0:
            responses_with_citations += 1
        if n_invalid > 0:
            responses_with_invalid_pre += 1

        # Post-verification citations remaining in resp.answer
        post_matches = [m.group(1).strip() for m in CITATION_PATTERN.finditer(resp.answer)]
        valid_chunk_ids = {str(ch.get("chunk_id")) for ch in resp.chunks_used}
        post_invalid = sum(1 for cid in post_matches if cid not in valid_chunk_ids)
        remaining_citations_post += len(post_matches)
        remaining_invalid_post += post_invalid

        if case.should_abstain:
            abstention_total += 1
            if resp.abstained:
                abstention_correct += 1
        else:
            answerable_total += 1
            if resp.abstained:
                answerable_abstained += 1

        per_case.append(
            {
                "id": case.id,
                "should_abstain": case.should_abstain,
                "abstained": resp.abstained,
                "e2e_ms": round(e2e_ms, 1),
                "retrieval_ms": round(ret_ms, 1),
                "citations_emitted": n_emitted,
                "citations_valid": n_valid,
                "citations_invalid": n_invalid,
                "post_citations": len(post_matches),
                "post_invalid": post_invalid,
            }
        )
        print(
            f"[{idx}/{len(cases)}] {case.id} e2e={e2e_ms:.0f}ms ret={ret_ms:.1f}ms "
            f"abstained={resp.abstained} cites={n_valid}/{n_emitted}",
            flush=True,
        )

    per_case.sort(key=lambda item: item["id"])

    evaluated = answerable_total + abstention_total
    answerable_answered = answerable_total - answerable_abstained
    overall_acc = (abstention_correct + answerable_answered) / max(1, evaluated)

    return {
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "queries_attempted": len(cases),
        "queries_succeeded": evaluated,
        "errors": errors,
        "citation_metrics": {
            "total_citations_emitted_pre": total_citations_emitted,
            "valid_citations_pre": valid_citations_emitted,
            "invalid_citations_pre": invalid_citations_emitted,
            "pre_verification_valid_rate": round(
                valid_citations_emitted / max(1, total_citations_emitted), 4
            ),
            "pre_verification_unverified_rate": round(
                invalid_citations_emitted / max(1, total_citations_emitted), 4
            ),
            "responses_with_unverified_citation_pre": responses_with_invalid_pre,
            "post_verification_citations": remaining_citations_post,
            "post_verification_valid_rate": round(
                (remaining_citations_post - remaining_invalid_post) / max(1, remaining_citations_post),
                4,
            ),
            "post_verification_unverified_rate": round(
                remaining_invalid_post / max(1, remaining_citations_post), 4
            ),
            "responses_with_citations": responses_with_citations,
        },
        "abstention_metrics": {
            "out_of_scope_total": abstention_total,
            "out_of_scope_correctly_abstained": abstention_correct,
            "abstention_accuracy_out_of_scope": round(
                abstention_correct / max(1, abstention_total), 4
            ),
            "answerable_total": answerable_total,
            "answerable_false_abstentions": answerable_abstained,
            "overall_abstention_classification_accuracy": round(overall_acc, 4),
        },
        "latency_ms": {
            "e2e_p50": round(_percentile(e2e_latencies, 50), 2),
            "e2e_p95": round(_percentile(e2e_latencies, 95), 2),
            "e2e_mean": round(sum(e2e_latencies) / max(1, len(e2e_latencies)), 2),
            "retrieval_p50": round(_percentile(retrieval_latencies, 50), 2),
            "retrieval_p95": round(_percentile(retrieval_latencies, 95), 2),
            "llm_p50": round(_percentile(llm_latencies, 50), 2),
            "llm_p95": round(_percentile(llm_latencies, 95), 2),
        },
        "per_case": per_case,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="ddb3ed86")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "benchmarks" / "eval_dataset.json"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "benchmarks" / "results.json"))
    parser.add_argument("--run-llm", action="store_true")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument("--llm-concurrency", type=int, default=4)
    parser.add_argument("--llm-timeout", type=float, default=300.0)
    parser.add_argument("--llm-limit", type=int, default=0)
    args = parser.parse_args()

    cfg = get_settings()
    storage = Storage(db_path=cfg.resolved_db_path)
    cases = load_eval_cases(Path(args.dataset))
    out_path = Path(args.output)

    rss_baseline = _rss_mb()
    t_model0 = time.perf_counter()
    embed_provider = create_embedding_provider(
        cfg.embedding_provider,
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
    )
    _ = embed_provider.embed_single("model warmup")
    model_load_sec = time.perf_counter() - t_model0
    rss_after_model = _rss_mb()

    index_base = cfg.resolved_indexes_dir / args.repo_id
    retriever = create_hybrid_retriever(args.repo_id, storage, index_base, embed_provider)
    graph = CodeGraph.load(index_base.with_suffix(".graph.json"))
    rss_after_index = _rss_mb()

    llm_cases = cases
    if args.llm_limit > 0:
        ans = [c for c in cases if not c.should_abstain]
        abst = [c for c in cases if c.should_abstain]
        n_abst = min(len(abst), max(2, args.llm_limit // 4 if args.llm_limit < 16 else len(abst)))
        n_ans = min(len(ans), max(1, args.llm_limit - n_abst))
        step = max(1, len(ans) // n_ans)
        sampled_ans = ans[::step][:n_ans]
        llm_cases = sampled_ans + abst[:n_abst]

    if args.llm_only and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results["answer_quality_and_llm"] = asyncio.run(
            benchmark_llm_grounding(
                storage,
                args.repo_id,
                retriever,
                graph,
                llm_cases,
                concurrency=args.llm_concurrency,
                timeout_seconds=args.llm_timeout,
            )
        )
    else:
        retrieval_results = evaluate_retrieval_variants(retriever, graph, cases)
        indexing_results = benchmark_indexing_speed(embed_provider)
        scale_results = collect_scale_stats(storage, cfg.resolved_indexes_dir)

        results = {
            "repository_id": args.repo_id,
            "dataset_summary": {
                "total_queries": len(cases),
                "answerable_queries": sum(1 for c in cases if not c.should_abstain),
                "abstention_queries": sum(1 for c in cases if c.should_abstain),
            },
            "retrieval_quality": retrieval_results,
            "indexing_performance": indexing_results,
            "scale": scale_results,
            "memory_footprint_mb": {
                "rss_baseline_python": rss_baseline,
                "rss_after_minilm_cpu_load": rss_after_model,
                "rss_after_repo_index_and_graph": rss_after_index,
                "cold_embedding_model_load_sec": round(model_load_sec, 3),
                "device": cfg.embedding_device,
            },
            "security_limits": {
                "max_zip_size_mb": cfg.max_zip_size_mb,
                "max_zip_expanded_mb": cfg.max_zip_expanded_mb,
                "max_zip_files": cfg.max_zip_files,
                "max_zip_depth": cfg.max_zip_depth,
                "max_file_size_bytes": cfg.max_file_size_bytes,
            },
        }

        if args.run_llm:
            results["answer_quality_and_llm"] = asyncio.run(
                benchmark_llm_grounding(
                    storage,
                    args.repo_id,
                    retriever,
                    graph,
                    llm_cases,
                    concurrency=args.llm_concurrency,
                    timeout_seconds=args.llm_timeout,
                )
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote benchmark results to {out_path}")


if __name__ == "__main__":
    main()
