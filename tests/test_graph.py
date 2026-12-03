"""Tests for the Code Knowledge Graph construction, queries, bounded expansion, and API."""

import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import main as api_main  # noqa: E402
from chunker import chunk_repository  # noqa: E402
from config import Settings  # noqa: E402
from database import Storage  # noqa: E402
from graph import CodeGraph, build_code_graph  # noqa: E402


def _create_sample_repo(root: Path) -> Path:
    (root / "auth").mkdir(parents=True)
    (root / "auth" / "handlers.py").write_text(
        "def authenticate(user: str, pw: str) -> bool:\n    return bool(user and pw)\n\n"
        "def login(user: str, pw: str) -> bool:\n    return authenticate(user, pw)\n",
        encoding="utf-8",
    )
    return root


def test_build_graph_edges_callers_callees_and_persistence(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path / "repo")
    chunks = chunk_repository(repo, repo_id="r1", revision_id="rev1")
    graph = build_code_graph(chunks)
    assert graph.graph.number_of_nodes() > 0
    assert graph.graph.number_of_edges() > 0

    login_chunk = next(c for c in chunks if c.metadata.symbol_name == "login")
    auth_chunk = next(c for c in chunks if c.metadata.symbol_name == "authenticate")

    assert auth_chunk.id in graph.get_callees(login_chunk.id)
    assert login_chunk.id in graph.get_callers(auth_chunk.id)

    expanded = graph.expand_bounded([login_chunk.id], max_hops=2, max_nodes=10)
    assert expanded
    assert all(item.hop in (1, 2) for item in expanded)
    assert all(0.0 < item.confidence <= 1.0 for item in expanded)

    graph_path = tmp_path / "r1.graph.json"
    graph.save(graph_path)
    reloaded = CodeGraph.load(graph_path)
    assert reloaded.graph.number_of_nodes() == graph.graph.number_of_nodes()
    assert reloaded.graph.number_of_edges() == graph.graph.number_of_edges()
    assert reloaded.get_callees(login_chunk.id) == graph.get_callees(login_chunk.id)


def test_graph_inherits_imports_and_tests_edges(tmp_path: Path) -> None:
    (tmp_path / "base.py").write_text("class Base:\n    pass\n", encoding="utf-8")
    (tmp_path / "child.py").write_text(
        "from base import Base\n\nclass Child(Base):\n    def run(self):\n        return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "test_child.py").write_text(
        "from child import Child\n\ndef test_child():\n    return Child().run()\n",
        encoding="utf-8",
    )

    chunks = chunk_repository(tmp_path, repo_id="g1", revision_id="v1")
    graph = build_code_graph(chunks)

    edge_types = {
        et
        for _, _, data in graph.graph.edges(data=True)
        for et in data.get("edge_types", [data.get("edge_type")])
        if et
    }
    assert {"CONTAINS", "IMPORTS", "INHERITS", "TESTS"} <= edge_types

    base_mod = next(
        c
        for c in chunks
        if c.metadata.file_path == "base.py" and c.metadata.chunk_type.value == "module"
    )
    child_mod = next(
        c
        for c in chunks
        if c.metadata.file_path == "child.py" and c.metadata.chunk_type.value == "module"
    )
    paths = graph.get_import_paths(child_mod.id, base_mod.id)
    assert paths == [[child_mod.id, base_mod.id]]


def test_graph_endpoints_filter_and_node_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _create_sample_repo(tmp_path / "repo")
    cfg = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="hash",
        llm_provider="mock",
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: cfg)
    monkeypatch.setattr(api_main, "storage", Storage(db_path=cfg.resolved_db_path))
    api_main.indexers.clear()
    api_main.retrievers.clear()
    api_main.graphs.clear()
    api_main.rag_pipelines.clear()

    client = TestClient(api_main.app)
    create_res = client.post(
        "/api/v1/repositories",
        json={"path": str(repo), "name": "sample-repo"},
    )
    assert create_res.status_code == 201
    repo_id = create_res.json()["id"]

    assert client.post(f"/api/v1/repositories/{repo_id}/index").status_code == 202
    st: dict[str, Any] = {}
    for _ in range(40):
        st = client.get(f"/api/v1/repositories/{repo_id}/index/status").json()
        if st.get("status") == "indexed":
            break
        time.sleep(0.05)
    assert st["status"] == "indexed"

    graph_res = client.get(
        f"/api/v1/repositories/{repo_id}/graph",
        params={"focus_symbol": "login", "depth": 2, "edge_types": "CALLS,CONTAINS"},
    )
    assert graph_res.status_code == 200
    data = graph_res.json()
    assert data["total_nodes"] > 0
    login_node = next(n for n in data["nodes"] if n["symbol_name"] == "login")

    detail_res = client.get(f"/api/v1/repositories/{repo_id}/graph/node/{login_node['id']}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["symbol_name"] == "login"
    assert len(detail["callees"]) >= 1
