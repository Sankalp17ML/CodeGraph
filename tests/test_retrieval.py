"""Tests for FAISS indexing, hybrid retrieval, citations, LLM pipeline, and FastAPI endpoints."""

import asyncio
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile

_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import main as api_main  # noqa: E402
from config import Settings  # noqa: E402
from database import Storage  # noqa: E402
from embeddings import HashEmbeddingProvider  # noqa: E402
from generator import (  # noqa: E402
    GenerationConfig,
    MockLLMProvider,
    OpenAICompatibleProvider,
    RAGPipeline,
    assemble_context,
    clean_text_for_speech,
    create_llm_provider,
    decode_audio_to_wav,
    extract_citations,
    verify_citations,
)
from graph import build_code_graph_from_storage  # noqa: E402
from retrieval import (  # noqa: E402
    EvalCase,
    HybridRetriever,
    RetrievalOrchestrator,
    SearchFilters,
    create_hybrid_retriever,
    evaluate_retrieval_mode,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    tokenize_code,
)
from vector_store import FAISSIndex, Indexer, IndexMetadataMismatchError  # noqa: E402


def _create_sample_repo(root: Path) -> Path:
    (root / "auth").mkdir(parents=True)
    (root / "auth" / "handlers.py").write_text(
        "def authenticate(user: str, pw: str) -> bool:\n    return bool(user and pw)\n\n"
        "def login(user: str, pw: str) -> bool:\n    return authenticate(user, pw)\n",
        encoding="utf-8",
    )
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_auth.py").write_text(
        "from auth.handlers import authenticate, login\n\n"
        "def test_hash_password() -> None:\n    assert login('a', 'b') is True\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Auth Demo\nLogin and authentication.\n", encoding="utf-8")
    return root


def test_tokenize_code_splits_camel_and_snake() -> None:
    tokens = tokenize_code("getUserById validate_email HTTPServer")
    assert {"get", "user", "by", "id", "validate", "email", "httpserver"} <= set(tokens)


def test_faiss_index_roundtrip_and_metadata_guards(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path / "repo")
    emb = HashEmbeddingProvider(dimension=64)
    storage = Storage(db_path=tmp_path / "codegraph.db")
    storage.create_repository(
        {
            "id": "r1",
            "name": "sample",
            "path": str(repo),
            "revision": "rev1",
            "status": "discovered",
        }
    )
    index_base = tmp_path / "indexes" / "r1"
    indexer = Indexer(
        repo_id="r1",
        revision_id="rev1",
        repo_root=repo,
        embedding_provider=emb,
        index_path=index_base,
        storage=storage,
    )
    total = indexer.index_repository()
    assert total > 0

    loaded = FAISSIndex.load(
        index_base, expected_dimension=64, expected_model_name=emb.model_name
    )
    assert loaded.ntotal == total

    with pytest.raises(IndexMetadataMismatchError, match="dimension"):
        FAISSIndex.load(index_base, expected_dimension=32)
    with pytest.raises(IndexMetadataMismatchError, match="model"):
        FAISSIndex.load(index_base, expected_model_name="other-model")


def test_hybrid_retriever_filters_and_orchestrator_eval(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path / "repo")
    emb = HashEmbeddingProvider(dimension=64)
    storage = Storage(db_path=tmp_path / "codegraph.db")
    storage.create_repository(
        {
            "id": "r1",
            "name": "sample",
            "path": str(repo),
            "revision": "rev1",
            "status": "indexed",
        }
    )
    index_base = tmp_path / "indexes" / "r1"
    indexer = Indexer(
        repo_id="r1",
        revision_id="rev1",
        repo_root=repo,
        embedding_provider=emb,
        index_path=index_base,
        storage=storage,
    )
    indexer.index_repository()

    retriever = create_hybrid_retriever("r1", storage, index_base, emb)
    for mode in ("vector", "bm25", "hybrid"):
        hits = retriever.search("login authenticate", k=5, mode=mode)
        assert hits

    test_only = retriever.search(
        "hash_password",
        k=5,
        mode="hybrid",
        filters=SearchFilters(path_prefix="tests/"),
    )
    assert test_only
    assert all(meta["file_path"].startswith("tests/") for _, _, meta in test_only)

    graph = build_code_graph_from_storage(storage, "r1")
    orchestrator = RetrievalOrchestrator(retriever, graph=graph)
    out = orchestrator.retrieve("How does login authenticate users?", k=5)
    assert out.items
    assert out.diagnostics.retrieval_ms >= 0

    assert recall_at_k([True, False, True], 2) == 1.0
    assert precision_at_k([True, False]) == 0.5
    assert reciprocal_rank([False, True, False]) == 0.5
    assert ndcg_at_k([True, False], 1) == 1.0

    eval_summary = evaluate_retrieval_mode(
        retriever,
        [
            EvalCase(
                id="c1",
                category="auth",
                question="login authenticate",
                expected_files=["auth/handlers.py"],
            )
        ],
        k=5,
        mode="hybrid",
    )
    assert eval_summary["mean_recall"] >= 0.0


def test_context_budget_citation_verification_and_abstention() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "file_path": "auth/handlers.py",
            "symbol_name": "login",
            "symbol_type": "function",
            "line_start": 10,
            "line_end": 20,
            "revision_id": "rev1",
            "content": "def login():\n    return authenticate()",
        }
    ]
    ctx, used = assemble_context(chunks, max_context_tokens=500)
    assert len(used) == 1
    assert "c1" in ctx

    answer = "Verified [citation: c1] and hallucinated [citation: missing_id] and stale"
    extracted = extract_citations(answer)
    assert [c.chunk_id for c in extracted] == ["c1", "missing_id"]

    cleaned, verified = verify_citations(answer, extracted, chunks, expected_revision_id="rev1")
    assert "[unverified-citation-removed]" in cleaned
    assert verified[0]["valid"] is True
    assert verified[1]["valid"] is False

    _, wrong_rev = verify_citations(
        "[citation: c1]", extracted[:1], chunks, expected_revision_id="rev2"
    )
    assert wrong_rev[0]["valid"] is False


def test_rag_pipeline_abstention_and_openai_provider_mock_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emb = HashEmbeddingProvider(dimension=64)
    storage = Storage(db_path=tmp_path / "codegraph.db")
    storage.create_repository(
        {
            "id": "empty",
            "name": "empty",
            "path": str(tmp_path),
            "revision": "r0",
            "status": "discovered",
        }
    )
    index = FAISSIndex(dimension=64, model_name=emb.model_name)
    retriever = HybridRetriever("empty", storage, index, emb)
    pipeline = RAGPipeline(
        repository_id="empty",
        storage=storage,
        index_path=tmp_path / "idx",
        retriever=retriever,
        llm_provider=MockLLMProvider(),
        embedding_provider=emb,
    )
    resp = asyncio.run(pipeline.query("Where is billing handled?"))
    assert resp.abstained is True
    assert resp.citations == []

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Answered [citation: c1]"}}]},
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_async_client)

    provider = OpenAICompatibleProvider(
        model_name="test-model",
        base_url="http://mock.local/v1",
        api_key="test-key",
    )
    reply = asyncio.run(
        provider.generate("Hello", GenerationConfig(temperature=0.0, max_tokens=128))
    )
    assert reply == "Answered [citation: c1]"
    assert captured["url"] == "http://mock.local/v1/chat/completions"
    assert captured["body"]["model"] == "test-model"

    nim_provider = create_llm_provider("nvidia_nim", model_name="poolside/laguna-xs-2.1")
    assert isinstance(nim_provider, OpenAICompatibleProvider)
    assert nim_provider._base_url == "https://integrate.api.nvidia.com/v1"


def test_fastapi_end_to_end_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="hash",
        llm_provider="mock",
        llm_api_key="nvapi-dummy-secret",
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: cfg)
    monkeypatch.setattr(api_main, "storage", Storage(db_path=cfg.resolved_db_path))
    api_main.indexers.clear()
    api_main.retrievers.clear()
    api_main.graphs.clear()
    api_main.rag_pipelines.clear()

    client = TestClient(api_main.app)
    assert client.get("/health").json()["status"] == "ok"
    settings_res = client.get("/api/v1/settings").json()
    assert settings_res["has_api_key"] is True
    assert "nvapi-dummy-secret" not in json.dumps(settings_res)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("demo/app.py", "def greet(name: str) -> str:\n    return f'hello {name}'\n")
        zf.writestr("demo/README.md", "# Demo\nGreets callers cleanly.\n")
    buf.seek(0)

    up = client.post(
        "/api/v1/repositories/upload",
        data={"name": "demo-zip"},
        files={"file": ("demo.zip", buf.getvalue(), "application/zip")},
    )
    assert up.status_code == 201, up.text
    repo_id = up.json()["id"]

    files_res = client.get(f"/api/v1/repositories/{repo_id}/files")
    assert files_res.status_code == 200
    assert files_res.json()["total"] == 2

    file_res = client.get(f"/api/v1/repositories/{repo_id}/file", params={"path": "app.py"})
    assert file_res.status_code == 200
    assert "def greet" in file_res.json()["content"]

    idx_res = client.post(f"/api/v1/repositories/{repo_id}/index")
    assert idx_res.status_code == 202

    st: dict[str, Any] = {}
    for _ in range(30):
        st = client.get(f"/api/v1/repositories/{repo_id}/index/status").json()
        if st.get("status") == "indexed":
            break
        time.sleep(0.05)
    assert st["status"] == "indexed"

    search_res = client.post(
        "/api/v1/search",
        json={"query": "greet", "repository_id": repo_id, "mode": "hybrid", "k": 5},
    )
    assert search_res.status_code == 200
    assert len(search_res.json()["results"]) >= 1

    query_res = client.post(
        "/api/v1/query",
        json={"question": "What does greet do?", "repository_id": repo_id, "k": 5},
    )
    assert query_res.status_code == 200
    body = query_res.json()
    assert body["citations"]
    assert all(c["valid"] for c in body["citations"])

    chats_res = client.get(f"/api/v1/repositories/{repo_id}/chats")
    assert chats_res.status_code == 200
    chats = chats_res.json()
    assert len(chats) == 1
    assert chats[0]["question"] == "What does greet do?"
    assert chats[0]["citations"]

    clear_res = client.delete(f"/api/v1/repositories/{repo_id}/chats")
    assert clear_res.status_code == 204
    assert client.get(f"/api/v1/repositories/{repo_id}/chats").json() == []

    del_res = client.delete(f"/api/v1/repositories/{repo_id}")
    assert del_res.status_code == 204


def test_voice_reference_upload_and_speak_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert clean_text_for_speech("### Title\n**Hello** [citation: c1] `foo`") == "Title Hello foo"

    t = np.linspace(0, 0.5, 8000, dtype=np.float32)
    samples = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    raw_wav = io.BytesIO()
    wavfile.write(raw_wav, 16000, samples)
    converted = decode_audio_to_wav(raw_wav.getvalue())
    assert converted[:4] == b"RIFF"

    cfg = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="hash",
        llm_provider="mock",
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: cfg)
    monkeypatch.setattr(api_main.voice_synthesizer, "is_available", lambda: True)
    monkeypatch.setattr(api_main.voice_synthesizer, "has_custom_weights", lambda: True)
    monkeypatch.setattr(
        api_main.voice_synthesizer, "synthesize_wav", lambda text, voice, wav: converted
    )

    client = TestClient(api_main.app)
    bad = client.post(
        "/api/v1/voice/reference",
        files={"file": ("bad.txt", b"not audio", "text/plain")},
    )
    assert bad.status_code == 400

    up = client.post(
        "/api/v1/voice/reference",
        files={"file": ("myvoice.wav", raw_wav.getvalue(), "audio/wav")},
    )
    assert up.status_code == 200
    assert up.json()["has_custom_voice"] is True
    assert up.json()["custom_voice_name"] == "myvoice.wav"

    st = client.get("/api/v1/voice/status").json()
    assert st["active_voice"] == "custom"

    spk = client.post("/api/v1/voice/speak", json={"text": "Hello [citation: c1]"})
    assert spk.status_code == 200
    assert spk.headers["content-type"].startswith("audio/wav")

    assert client.delete("/api/v1/voice/reference").status_code == 204
    assert client.get("/api/v1/voice/status").json()["has_custom_voice"] is False
