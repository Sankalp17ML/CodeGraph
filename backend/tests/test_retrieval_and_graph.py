"""Tests for M5 (hybrid retrieval), M6 (code graph), and M7 (orchestrator)."""

from pathlib import Path

from app.chunking import chunk_repository
from app.embeddings import HashEmbeddingProvider
from app.indexing import Indexer
from app.retrieval import (
    CodeGraph,
    HybridRetriever,
    RetrievalOrchestrator,
    SearchFilters,
    build_code_graph,
    tokenize_code,
)

SAMPLE_REPO = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"


def test_tokenize_code_splits_snake_and_camel() -> None:
    tokens = tokenize_code("hash_password UserSession")
    assert "hash_password" in tokens
    assert "hash" in tokens
    assert "password" in tokens
    assert "usersession" in tokens
    assert "user" in tokens
    assert "session" in tokens


def test_hybrid_modes_fusion_and_filters(tmp_path: Path) -> None:
    provider = HashEmbeddingProvider(dimension=128)
    index_path = tmp_path / "idx"
    indexer = Indexer(
        repo_id="sample",
        revision_id="rev1",
        repo_root=SAMPLE_REPO,
        embedding_provider=provider,
        index_path=index_path,
    )
    indexer.index_repository()
    chunks = chunk_repository(SAMPLE_REPO, "sample", "rev1")

    retriever = HybridRetriever(
        repository_id="sample",
        storage=None,
        faiss_index=indexer.index,
        embedding_provider=provider,
    )
    retriever.build_bm25_index(chunks)

    bm25_res = retriever.search("hash_password pbkdf2", k=5, mode="bm25")
    vec_res = retriever.search("hash_password pbkdf2", k=5, mode="vector")
    rrf_res = retriever.search("hash_password pbkdf2", k=5, mode="hybrid", fusion="rrf")
    lin_res = retriever.search("hash_password pbkdf2", k=5, mode="hybrid", fusion="linear")

    assert bm25_res and bm25_res[0][2]["symbol_name"] == "hash_password"
    assert len(vec_res) > 0
    assert rrf_res and rrf_res[0][2]["retrieval_signals"]["fusion"] == "rrf"
    assert lin_res and lin_res[0][2]["retrieval_signals"]["fusion"] == "linear"

    filtered = retriever.search(
        "user",
        k=10,
        mode="bm25",
        filters=SearchFilters(path_prefix="utils/"),
    )
    assert all(meta["file_path"].startswith("utils/") for _, _, meta in filtered)


def test_code_graph_relationships_queries_and_persistence(tmp_path: Path) -> None:
    # Build a small repo exercising INHERITS, IMPORTS, CALLS, CONTAINS, and TESTS
    repo = tmp_path / "mini_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "base.py").write_text(
        "class BaseService:\n    def ping(self) -> str:\n        return 'pong'\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "impl.py").write_text(
        "from pkg.base import BaseService\n\n"
        "class AuthService(BaseService):\n"
        "    def run(self) -> str:\n"
        "        return helper_fn()\n\n"
        "def helper_fn() -> str:\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_impl.py").write_text(
        "from pkg.impl import helper_fn\n\n"
        "def test_helper() -> None:\n"
        "    assert helper_fn() == 'ok'\n",
        encoding="utf-8",
    )

    chunks = chunk_repository(repo, "mini", "rev1")
    graph = build_code_graph(chunks)

    by_symbol = {c.metadata.symbol_name: c for c in chunks}
    auth_cls = by_symbol["AuthService"]
    base_cls = by_symbol["BaseService"]
    run_method = by_symbol["run"]
    helper_fn = by_symbol["helper_fn"]
    test_fn = by_symbol["test_helper"]
    impl_mod = by_symbol["pkg.impl"]
    base_mod = by_symbol["pkg.base"]

    # INHERITS
    assert base_cls.id in graph.get_neighbors(auth_cls.id, edge_type="INHERITS", direction="out")
    # CONTAINS
    assert run_method.id in graph.get_neighbors(auth_cls.id, edge_type="CONTAINS", direction="out")
    # IMPORTS
    assert graph.get_import_paths(impl_mod.id, base_mod.id) == [[impl_mod.id, base_mod.id]]
    # CALLS
    assert helper_fn.id in graph.get_callees(run_method.id)
    assert run_method.id in graph.get_callers(helper_fn.id)
    # TESTS
    assert helper_fn.id in graph.get_neighbors(test_fn.id, edge_type="TESTS", direction="out")

    # Bounded expansion
    expanded = graph.expand_bounded([run_method.id], max_hops=1, max_nodes=2)
    assert len(expanded) <= 2

    # Save and reload deterministically
    graph_path = tmp_path / "graph.json"
    graph.save(graph_path)
    reloaded = CodeGraph.load(graph_path)
    assert reloaded.to_dict() == graph.to_dict()


def test_retrieval_orchestrator_explains_selection(tmp_path: Path) -> None:
    provider = HashEmbeddingProvider(dimension=128)
    index_path = tmp_path / "idx"
    indexer = Indexer(
        repo_id="sample",
        revision_id="rev1",
        repo_root=SAMPLE_REPO,
        embedding_provider=provider,
        index_path=index_path,
    )
    indexer.index_repository()
    chunks = chunk_repository(SAMPLE_REPO, "sample", "rev1")
    graph = build_code_graph(chunks)

    retriever = HybridRetriever(
        repository_id="sample",
        storage=None,
        faiss_index=indexer.index,
        embedding_provider=provider,
    )
    retriever.build_bm25_index(chunks)

    orchestrator = RetrievalOrchestrator(retriever=retriever, graph=graph)
    output = orchestrator.retrieve(
        query="login authenticate",
        k=3,
        rerank=True,
        expand_graph=True,
        graph_max_hops=1,
        graph_max_nodes=4,
    )

    assert output.diagnostics.seed_count == 3
    assert output.diagnostics.total_returned >= 3
    assert all(item.source_reason for item in output.items)
    assert output.diagnostics.total_ms >= 0.0
