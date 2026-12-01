"""End-to-end API tests covering M9 endpoints, ZIP upload, graph, search, RAG, and cleanup."""

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.core.config import Settings
from app.main import app
from app.storage import Storage

SAMPLE_REPO = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(
        data_dir=tmp_path / ".codegraph",
        embedding_provider="hash",
        llm_provider="mock",
        permitted_roots=str(SAMPLE_REPO.parent),
    )
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    routes.storage = Storage(db_path=settings.resolved_db_path)
    routes.indexers.clear()
    routes.retrievers.clear()
    routes.graphs.clear()
    routes.rag_pipelines.clear()
    return settings


def test_full_api_lifecycle_local_repo(isolated_env: Settings) -> None:
    client = TestClient(app)

    # 1. Path outside permitted_roots should be rejected
    resp_forbidden = client.post("/api/v1/repositories", json={"path": "/tmp"})
    assert resp_forbidden.status_code == 403

    # 2. Register sample_repo
    resp = client.post(
        "/api/v1/repositories",
        json={"path": str(SAMPLE_REPO), "name": "sample-repo"},
    )
    assert resp.status_code == 201
    repo = resp.json()
    repo_id = repo["id"]
    assert repo["total_files"] >= 6
    assert repo["languages"]["python"] >= 5

    # 3. File listing and source viewer (including traversal protection)
    files_resp = client.get(f"/api/v1/repositories/{repo_id}/files")
    assert files_resp.status_code == 200
    assert any(f["path"] == "auth/handlers.py" for f in files_resp.json()["files"])

    file_resp = client.get(
        f"/api/v1/repositories/{repo_id}/file", params={"path": "auth/handlers.py"}
    )
    assert file_resp.status_code == 200
    assert "def hash_password" in file_resp.json()["content"]

    escape_resp = client.get(
        f"/api/v1/repositories/{repo_id}/file", params={"path": "../../etc/passwd"}
    )
    assert escape_resp.status_code == 403

    # 4. Trigger indexing (TestClient runs BackgroundTasks synchronously before returning)
    idx_resp = client.post(f"/api/v1/repositories/{repo_id}/index")
    assert idx_resp.status_code == 202

    status_resp = client.get(f"/api/v1/repositories/{repo_id}/index/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "indexed"
    assert status_resp.json()["total_chunks"] > 0

    # 5. Hybrid search (with and without path filter)
    search_resp = client.post(
        "/api/v1/search",
        json={"query": "hash_password", "repository_id": repo_id, "k": 5, "mode": "hybrid"},
    )
    assert search_resp.status_code == 200
    top_symbols = [r["symbol_name"] for r in search_resp.json()["results"]]
    assert "hash_password" in top_symbols

    filtered_search = client.post(
        "/api/v1/search",
        json={
            "query": "hash_password",
            "repository_id": repo_id,
            "k": 5,
            "mode": "hybrid",
            "path_prefix": "auth/",
        },
    )
    assert filtered_search.status_code == 200
    assert filtered_search.json()["results"][0]["symbol_name"] == "hash_password"

    # 6. Graph endpoint & node detail
    graph_resp = client.get(f"/api/v1/repositories/{repo_id}/graph")
    assert graph_resp.status_code == 200
    gdata = graph_resp.json()
    assert gdata["total_nodes"] > 0
    assert gdata["total_edges"] > 0
    first_node_id = gdata["nodes"][0]["id"]

    node_resp = client.get(f"/api/v1/repositories/{repo_id}/graph/node/{first_node_id}")
    assert node_resp.status_code == 200
    assert node_resp.json()["id"] == first_node_id

    # 7. Grounded RAG query
    q_resp = client.post(
        "/api/v1/query",
        json={"question": "How does login authenticate users?", "repository_id": repo_id},
    )
    assert q_resp.status_code == 200
    qdata = q_resp.json()
    assert qdata["chunks_used"] > 0
    assert len(qdata["citations"]) >= 1
    assert all(c["valid"] for c in qdata["citations"])
    assert len(qdata["evidence"]) >= 1
    assert qdata["revision_id"] == repo["revision"]

    # 8. Delete removes metadata and artifacts
    del_resp = client.delete(f"/api/v1/repositories/{repo_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/repositories/{repo_id}").status_code == 404
    assert not (isolated_env.resolved_indices_dir / f"{repo_id}.faiss").exists()


def test_zip_upload_and_traversal_rejection(isolated_env: Settings) -> None:
    client = TestClient(app)

    # Malicious traversal ZIP rejected
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.py", "print('x')\n")
    bad_buf.seek(0)
    bad_resp = client.post(
        "/api/v1/repositories/upload",
        files={"file": ("evil.zip", bad_buf, "application/zip")},
    )
    assert bad_resp.status_code == 400

    # Valid ZIP accepted, indexed, and deleted cleanly
    good_buf = io.BytesIO()
    with zipfile.ZipFile(good_buf, "w") as zf:
        zf.writestr("demo/app.py", "def greet(name: str) -> str:\n    return f'hi {name}'\n")
        zf.writestr("demo/README.md", "# Demo\nSample readme\n")
    good_buf.seek(0)

    up_resp = client.post(
        "/api/v1/repositories/upload",
        files={"file": ("demo.zip", good_buf, "application/zip")},
        data={"name": "zip-demo"},
    )
    assert up_resp.status_code == 201
    repo = up_resp.json()
    assert repo["source_type"] == "zip"
    assert repo["total_files"] == 2
    extracted_path = Path(repo["path"])
    assert extracted_path.exists()

    del_resp = client.delete(f"/api/v1/repositories/{repo['id']}")
    assert del_resp.status_code == 204
    assert not extracted_path.exists()
