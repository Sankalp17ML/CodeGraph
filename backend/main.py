"""FastAPI application and all API endpoints for CodeGraph."""

import asyncio
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware

# Ensure backend/ is importable whether invoked as `uvicorn main:app --app-dir backend` or `backend.main:app`
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from config import Settings, configure_logging, get_logger, get_settings  # noqa: E402
from database import Storage  # noqa: E402
from embeddings import EmbeddingProvider, create_embedding_provider  # noqa: E402
from generator import (  # noqa: E402
    CATALOG_VOICES,
    GenerationConfig,
    RAGPipeline,
    VoiceCloningUnavailableError,
    VoiceSynthesizer,
    create_rag_pipeline,
    decode_audio_to_wav,
)
from graph import CodeGraph, build_code_graph_from_storage  # noqa: E402
from ingestion import UnsafeArchiveError, build_inventory, guess_language, safe_extract_zip  # noqa: E402
from retrieval import HybridRetriever, SearchFilters, create_hybrid_retriever  # noqa: E402
from schemas import (  # noqa: E402
    ChatTurnResponse,
    CitationResponse,
    EvidenceItemResponse,
    FileContentResponse,
    FileEntryResponse,
    FileListResponse,
    QueryRequest,
    QueryResponse,
    RepositoryCreate,
    RepositoryResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SpeakRequest,
    VoiceStatusResponse,
)
from vector_store import Indexer  # noqa: E402

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)

_FORBIDDEN_PREFIXES = ("/etc", "/proc", "/sys", "/dev", "/root", "/boot")

storage = Storage()
indexers: dict[str, Indexer] = {}
retrievers: dict[str, HybridRetriever] = {}
graphs: dict[str, CodeGraph] = {}
rag_pipelines: dict[str, RAGPipeline] = {}
voice_synthesizer = VoiceSynthesizer()

app = FastAPI(
    title="CodeGraph API",
    description="Codebase intelligence platform with hybrid RAG and relationship graph",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


def _get_embedding_provider(cfg: Settings) -> EmbeddingProvider:
    if cfg.embedding_provider == "sentence_transformer":
        return create_embedding_provider(
            "sentence_transformer",
            model_name=cfg.embedding_model,
            device=cfg.embedding_device,
        )
    return create_embedding_provider(cfg.embedding_provider)


def _index_base_path(repo_id: str, cfg: Settings) -> Path:
    base = cfg.resolved_indexes_dir / repo_id
    base.parent.mkdir(parents=True, exist_ok=True)
    return base


def _validate_local_repo_path(raw_path: str, cfg: Settings) -> Path:
    repo_path = Path(raw_path).expanduser().resolve()
    path_str = str(repo_path)
    for prefix in _FORBIDDEN_PREFIXES:
        if path_str == prefix or path_str.startswith(prefix + "/"):
            raise HTTPException(status_code=403, detail="Access to system path is not permitted")

    permitted = cfg.permitted_root_paths
    if permitted and not any(repo_path.is_relative_to(root) for root in permitted):
        raise HTTPException(
            status_code=403, detail="Path is outside configured permitted repository roots"
        )
    if not repo_path.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {raw_path}")
    if not repo_path.is_dir():
        raise HTTPException(status_code=400, detail="Path must be a directory")
    return repo_path


def _resolve_git_or_content_revision(repo_path: Path, content_fingerprint: str) -> str:
    git_head = repo_path / ".git" / "HEAD"
    if git_head.exists():
        try:
            head_text = git_head.read_text(encoding="utf-8", errors="ignore").strip()
            if head_text.startswith("ref: "):
                ref_path = repo_path / ".git" / head_text.removeprefix("ref: ").strip()
                if ref_path.exists():
                    return ref_path.read_text(encoding="utf-8", errors="ignore").strip()[:12]
            return head_text[:12]
        except Exception:
            pass
    return content_fingerprint or "snapshot"


def _repo_to_response(repo: dict[str, Any]) -> RepositoryResponse:
    return RepositoryResponse(
        id=repo["id"],
        name=repo["name"],
        path=repo["path"],
        revision=repo["revision"],
        status=repo["status"],
        total_files=int(repo.get("total_files", 0)),
        total_chunks=int(repo.get("total_chunks", 0)),
        ignored_files_count=int(repo.get("ignored_files_count", 0)),
        languages=repo.get("languages") or {},
        source_type=repo.get("source_type", "local"),
        error=repo.get("error"),
    )


@router.post("/repositories", response_model=RepositoryResponse, status_code=201)
async def create_repository(repo: RepositoryCreate) -> RepositoryResponse:
    cfg = get_settings()
    repo_path = _validate_local_repo_path(repo.path, cfg)

    repo_id = str(uuid.uuid4())[:8]
    repo_name = repo.name or repo_path.name
    inventory = build_inventory(repo_path, max_file_size=cfg.max_file_size_bytes)
    revision = repo.revision or _resolve_git_or_content_revision(
        repo_path, inventory.content_fingerprint
    )
    repo_data = {
        "id": repo_id,
        "name": repo_name,
        "path": str(repo_path),
        "revision": revision,
        "status": "discovered",
        "total_files": inventory.total_files,
        "ignored_files_count": inventory.ignored_files_count,
        "languages": inventory.languages,
        "source_type": "local",
    }
    storage.create_repository(repo_data)
    logger.info("repository_added", repo_id=repo_id, name=repo_name, files=inventory.total_files)
    return _repo_to_response({**repo_data, "total_chunks": 0})


@router.post("/repositories/upload", response_model=RepositoryResponse, status_code=201)
async def upload_repository_zip(
    file: UploadFile = File(...),
    name: str | None = Form(None),
) -> RepositoryResponse:
    cfg = get_settings()
    filename = file.filename or "repository.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip archives are supported")

    max_zip_bytes = cfg.max_zip_size_mb * 1024 * 1024
    repo_id = str(uuid.uuid4())[:8]
    repos_dir = cfg.resolved_repositories_dir
    repos_dir.mkdir(parents=True, exist_ok=True)
    dest_dir = (repos_dir / repo_id).resolve()

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        total_read = 0
        try:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_zip_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"ZIP exceeds max size of {cfg.max_zip_size_mb} MB",
                    )
                tmp.write(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    try:
        safe_extract_zip(
            zip_path=tmp_path,
            dest_dir=dest_dir,
            max_zip_size_bytes=max_zip_bytes,
            max_expanded_bytes=cfg.max_zip_expanded_mb * 1024 * 1024,
            max_files=cfg.max_zip_files,
            max_depth=cfg.max_zip_depth,
        )
    except UnsafeArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    inventory = build_inventory(dest_dir, max_file_size=cfg.max_file_size_bytes)
    repo_name = name or Path(filename).stem
    repo_data = {
        "id": repo_id,
        "name": repo_name,
        "path": str(dest_dir),
        "revision": inventory.content_fingerprint or "zip-snapshot",
        "status": "discovered",
        "total_files": inventory.total_files,
        "ignored_files_count": inventory.ignored_files_count,
        "languages": inventory.languages,
        "source_type": "zip",
    }
    storage.create_repository(repo_data)
    logger.info("zip_repository_uploaded", repo_id=repo_id, files=inventory.total_files)
    return _repo_to_response({**repo_data, "total_chunks": 0})


@router.get("/repositories", response_model=list[RepositoryResponse])
async def list_repositories() -> list[RepositoryResponse]:
    return [_repo_to_response(repo) for repo in storage.list_repositories()]


@router.get("/repositories/{repo_id}", response_model=RepositoryResponse)
async def get_repository(repo_id: str) -> RepositoryResponse:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    return _repo_to_response(repo)


@router.delete("/repositories/{repo_id}", status_code=204)
async def delete_repository(repo_id: str) -> None:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    indexers.pop(repo_id, None)
    retrievers.pop(repo_id, None)
    graphs.pop(repo_id, None)
    rag_pipelines.pop(repo_id, None)

    cfg = get_settings()
    base = _index_base_path(repo_id, cfg)
    for suffix in (".faiss", ".ids.pkl", ".meta.json", ".graph.json"):
        base.with_suffix(suffix).unlink(missing_ok=True)

    if repo.get("source_type") == "zip":
        repo_path = Path(repo["path"]).resolve()
        repos_dir = cfg.resolved_repositories_dir.resolve()
        if repo_path.is_relative_to(repos_dir) and repo_path.exists():
            shutil.rmtree(repo_path, ignore_errors=True)

    storage.delete_repository(repo_id)
    logger.info("repository_deleted", repo_id=repo_id)


@router.get("/repositories/{repo_id}/files", response_model=FileListResponse)
async def list_repository_files(
    repo_id: str,
    language: str | None = Query(None),
    search: str | None = Query(None),
) -> FileListResponse:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    repo_root = Path(repo["path"])
    if not repo_root.exists():
        raise HTTPException(status_code=404, detail="Repository directory no longer exists")

    inventory = build_inventory(repo_root, max_file_size=get_settings().max_file_size_bytes)
    entries = [
        FileEntryResponse(
            path=f.path,
            extension=f.extension,
            language=f.language,
            size_bytes=f.size_bytes,
            line_count=f.line_count,
        )
        for f in inventory.files
        if (not language or f.language == language)
        and (not search or search.lower() in f.path.lower())
    ]
    return FileListResponse(
        repository_id=repo_id,
        files=entries,
        total=len(entries),
        ignored_files_count=inventory.ignored_files_count,
    )


@router.get("/repositories/{repo_id}/file", response_model=FileContentResponse)
async def read_repository_file(
    repo_id: str, path: str = Query(..., min_length=1)
) -> FileContentResponse:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    repo_root = Path(repo["path"]).resolve()
    target = (repo_root / path).resolve()
    if not target.is_relative_to(repo_root):
        raise HTTPException(status_code=403, detail="Path escapes repository root")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    cfg = get_settings()
    if target.stat().st_size > cfg.max_file_size_bytes:
        raise HTTPException(status_code=413, detail="File exceeds inspectable size limit")

    content = target.read_text(encoding="utf-8", errors="replace")
    return FileContentResponse(
        repository_id=repo_id,
        revision=repo["revision"],
        path=str(target.relative_to(repo_root)),
        language=guess_language(target),
        line_count=len(content.splitlines()),
        content=content,
    )


def _index_repository_task(repo_id: str, job_id: str) -> None:
    cfg = get_settings()
    repo = storage.get_repository(repo_id)
    if not repo:
        storage.update_job(job_id, "error", error="Repository not found", finished=True)
        return

    storage.update_repository_status(repo_id, "indexing", 0, None)
    storage.update_job(job_id, "running")
    try:
        embedding_provider = _get_embedding_provider(cfg)
        index_path = _index_base_path(repo_id, cfg)
        indexer = Indexer(
            repo_id=repo_id,
            revision_id=repo["revision"],
            repo_root=Path(repo["path"]),
            embedding_provider=embedding_provider,
            index_path=index_path,
            index_type="flat",
            storage=storage,
        )
        total_chunks = indexer.index_repository()
        graph = build_code_graph_from_storage(storage, repo_id)
        graph.save(index_path.with_suffix(".graph.json"))

        indexers[repo_id] = indexer
        graphs[repo_id] = graph
        retrievers.pop(repo_id, None)
        rag_pipelines.pop(repo_id, None)

        storage.update_repository_status(repo_id, "indexed", total_chunks, None)
        storage.update_job(job_id, "completed", total_chunks=total_chunks, finished=True)
        logger.info("repository_indexed", repo_id=repo_id, chunks=total_chunks)
    except Exception as exc:
        logger.error("repository_index_failed", repo_id=repo_id, error=str(exc))
        storage.update_repository_status(repo_id, "error", 0, str(exc))
        storage.update_job(job_id, "failed", error=str(exc), finished=True)


@router.post("/repositories/{repo_id}/index", status_code=202)
async def index_repository(repo_id: str, background_tasks: BackgroundTasks) -> dict[str, str]:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repo["status"] == "indexing":
        raise HTTPException(status_code=409, detail="Repository is already being indexed")

    job_id = str(uuid.uuid4())[:10]
    storage.create_job(job_id, repo_id, status="queued")
    background_tasks.add_task(_index_repository_task, repo_id, job_id)
    return {"message": "Indexing started", "repository_id": repo_id, "job_id": job_id}


@router.get("/repositories/{repo_id}/index/status")
async def get_index_status(repo_id: str) -> dict[str, Any]:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    return {
        "repository_id": repo_id,
        "status": repo["status"],
        "total_chunks": int(repo.get("total_chunks", 0)),
        "error": repo.get("error"),
        "job": storage.get_latest_job(repo_id),
    }


def _load_or_build_graph(repo_id: str) -> CodeGraph:
    if repo_id in graphs:
        return graphs[repo_id]
    graph_path = _index_base_path(repo_id, get_settings()).with_suffix(".graph.json")
    graph = (
        CodeGraph.load(graph_path)
        if graph_path.exists()
        else build_code_graph_from_storage(storage, repo_id)
    )
    graphs[repo_id] = graph
    return graph


@router.get("/repositories/{repo_id}/graph")
async def get_repository_graph(
    repo_id: str,
    node_id: str | None = Query(None),
    edge_type: str | None = Query(None),
    depth: int = Query(2, ge=1, le=4),
    max_nodes: int = Query(150, ge=1, le=500),
    search: str | None = Query(None),
) -> dict[str, Any]:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repo["status"] != "indexed":
        raise HTTPException(status_code=400, detail="Repository is not indexed")

    graph = _load_or_build_graph(repo_id)
    raw = graph.to_dict(include_content=False)
    nodes, edges = raw["nodes"], raw["edges"]
    allowed_edge_types = (
        {t.strip().upper() for t in edge_type.split(",") if t.strip()} if edge_type else None
    )

    selected_ids: set[str] | None = None
    if node_id:
        if node_id not in graph.graph:
            raise HTTPException(status_code=404, detail="Graph node not found")
        expanded = graph.expand_bounded(
            [node_id], max_hops=depth, max_nodes=max_nodes - 1, edge_types=allowed_edge_types
        )
        selected_ids = {node_id, *(n.chunk_id for n in expanded)}
    elif search:
        term = search.lower()
        matches = [
            n["id"]
            for n in nodes
            if term in str(n.get("symbol_name") or "").lower()
            or term in str(n.get("file_path") or "").lower()
        ][:20]
        expanded = graph.expand_bounded(
            matches,
            max_hops=1,
            max_nodes=max(0, max_nodes - len(matches)),
            edge_types=allowed_edge_types,
        )
        selected_ids = set(matches) | {n.chunk_id for n in expanded}

    if selected_ids is not None:
        nodes = [n for n in nodes if n["id"] in selected_ids]
    elif len(nodes) > max_nodes:
        nodes = nodes[:max_nodes]

    node_id_set = {n["id"] for n in nodes}
    filtered_edges = [
        e
        for e in edges
        if e["source"] in node_id_set
        and e["target"] in node_id_set
        and (
            not allowed_edge_types
            or (
                {str(t).upper() for t in e.get("edge_types", [e.get("edge_type", "")])}
                & allowed_edge_types
            )
        )
    ]

    return {
        "repository_id": repo_id,
        "total_nodes": graph.graph.number_of_nodes(),
        "total_edges": graph.graph.number_of_edges(),
        "truncated": len(nodes) < graph.graph.number_of_nodes(),
        "nodes": nodes,
        "edges": filtered_edges,
    }


@router.get("/repositories/{repo_id}/graph/node/{node_id}")
async def get_graph_node_detail(repo_id: str, node_id: str) -> dict[str, Any]:
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    graph = _load_or_build_graph(repo_id)
    if node_id not in graph.graph:
        raise HTTPException(status_code=404, detail="Graph node not found")

    node_data = dict(graph.graph.nodes[node_id])
    outbound = [
        {
            "target": v,
            "symbol_name": graph.graph.nodes[v].get("symbol_name"),
            "file_path": graph.graph.nodes[v].get("file_path"),
            "edge_type": d.get("edge_type"),
            "confidence": d.get("confidence", 1.0),
        }
        for _, v, d in sorted(graph.graph.out_edges(node_id, data=True))
    ]
    inbound = [
        {
            "source": u,
            "symbol_name": graph.graph.nodes[u].get("symbol_name"),
            "file_path": graph.graph.nodes[u].get("file_path"),
            "edge_type": d.get("edge_type"),
            "confidence": d.get("confidence", 1.0),
        }
        for u, _, d in sorted(graph.graph.in_edges(node_id, data=True))
    ]
    return {
        "id": node_id,
        **node_data,
        "outbound": outbound,
        "inbound": inbound,
        "callers": graph.get_callers(node_id),
        "callees": graph.get_callees(node_id),
    }


def _get_or_load_retriever(repo_id: str) -> HybridRetriever:
    if repo_id in retrievers:
        return retrievers[repo_id]
    cfg = get_settings()
    retriever = create_hybrid_retriever(
        repo_id, storage, _index_base_path(repo_id, cfg), _get_embedding_provider(cfg)
    )
    retrievers[repo_id] = retriever
    return retriever


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    repo_ids = (
        [request.repository_id]
        if request.repository_id
        else [r["id"] for r in storage.list_repositories() if r["status"] == "indexed"]
    )
    filters = SearchFilters(
        path_prefix=request.path_prefix,
        language=request.language,
        symbol_type=request.symbol_type,
    )
    all_results: list[SearchResult] = []
    for repo_id in repo_ids:
        repo = storage.get_repository(repo_id)
        if not repo or repo["status"] != "indexed":
            continue
        retriever = _get_or_load_retriever(repo_id)
        for chunk_id, score, meta in retriever.search(
            query=request.query,
            k=request.k,
            alpha=request.alpha,
            mode=request.mode,
            fusion=request.fusion,
            filters=filters,
        ):
            all_results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    content=meta.get("content", ""),
                    file_path=meta.get("file_path", ""),
                    symbol_name=meta.get("symbol_name"),
                    symbol_type=meta.get("symbol_type"),
                    chunk_type=meta.get("chunk_type", ""),
                    line_start=int(meta.get("line_start", 0)),
                    line_end=int(meta.get("line_end", 0)),
                    score=float(score),
                    repository_id=repo_id,
                    signals=meta.get("retrieval_signals", {}),
                )
            )
    all_results.sort(key=lambda r: r.score, reverse=True)
    return SearchResponse(results=all_results[: request.k], total=len(all_results))


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    repo = storage.get_repository(request.repository_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repo["status"] != "indexed":
        raise HTTPException(
            status_code=400, detail=f"Repository not indexed. Status: {repo['status']}"
        )

    cfg = get_settings()
    if request.repository_id not in rag_pipelines:
        rag_pipelines[request.repository_id] = create_rag_pipeline(
            repository_id=request.repository_id,
            storage=storage,
            index_path=_index_base_path(request.repository_id, cfg),
            embedding_provider=_get_embedding_provider(cfg),
            llm_provider_type=cfg.llm_provider,
        )

    pipeline = rag_pipelines[request.repository_id]
    response = await pipeline.query(
        question=request.question,
        k=request.k,
        alpha=request.alpha,
        mode=request.mode,
        fusion=request.fusion,
        expand_graph=request.expand_graph,
        rerank=request.rerank,
        generation_config=GenerationConfig(
            temperature=request.temperature, max_tokens=request.max_tokens
        ),
    )

    payload = QueryResponse(
        answer=response.answer,
        citations=[CitationResponse(**c) for c in response.citations],
        chunks_used=len(response.chunks_used),
        evidence=[
            EvidenceItemResponse(
                chunk_id=str(ch.get("chunk_id", "")),
                file_path=str(ch.get("file_path", "")),
                symbol_name=ch.get("symbol_name"),
                symbol_type=ch.get("symbol_type"),
                chunk_type=str(ch.get("chunk_type", "")),
                line_start=int(ch.get("line_start", 0)),
                line_end=int(ch.get("line_end", 0)),
                score=float(ch.get("score", 0.0)),
                source_reason=str(ch.get("source_reason", "")),
                is_graph_expanded=bool(ch.get("is_graph_expanded", False)),
                content=str(ch.get("content", "")),
            )
            for ch in response.chunks_used
        ],
        query=response.query,
        repository_id=response.repository_id,
        revision_id=response.revision_id,
        abstained=response.abstained,
        diagnostics=response.diagnostics,
    )
    storage.save_chat_turn(
        {
            "id": str(uuid.uuid4())[:12],
            "repository_id": response.repository_id,
            "question": request.question,
            "answer": payload.answer,
            "citations": [c.model_dump() for c in payload.citations],
            "evidence": [e.model_dump() for e in payload.evidence],
            "chunks_used": payload.chunks_used,
            "revision_id": payload.revision_id,
            "abstained": payload.abstained,
        }
    )
    return payload


@router.get("/repositories/{repo_id}/chats", response_model=list[ChatTurnResponse])
async def list_repository_chats(
    repo_id: str, limit: int = Query(50, ge=1, le=200)
) -> list[ChatTurnResponse]:
    if not storage.get_repository(repo_id):
        raise HTTPException(status_code=404, detail="Repository not found")
    return [ChatTurnResponse(**row) for row in storage.list_chat_turns(repo_id, limit=limit)]


@router.delete("/repositories/{repo_id}/chats", status_code=204)
async def clear_repository_chats(repo_id: str) -> None:
    if not storage.get_repository(repo_id):
        raise HTTPException(status_code=404, detail="Repository not found")
    storage.delete_chat_turns_by_repository(repo_id)


@router.get("/settings")
async def get_runtime_settings() -> dict[str, Any]:
    cfg = get_settings()
    return {
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "llm_base_url": cfg.llm_base_url,
        "has_api_key": bool(cfg.llm_api_key.strip()),
        "embedding_provider": cfg.embedding_provider,
        "embedding_model": cfg.embedding_model,
        "embedding_device": cfg.embedding_device,
    }


def _voice_files(cfg: Settings) -> tuple[Path, Path]:
    vdir = cfg.resolved_voice_dir
    return vdir / "custom_voice.wav", vdir / "custom_voice.meta.json"


def _build_voice_status(cfg: Settings, error: str | None = None) -> VoiceStatusResponse:
    wav_path, meta_path = _voice_files(cfg)
    has_custom = wav_path.exists()
    custom_name: str | None = None
    if has_custom and meta_path.exists():
        try:
            custom_name = json.loads(meta_path.read_text(encoding="utf-8")).get("filename")
        except Exception:
            custom_name = "custom_voice.wav"
    available = voice_synthesizer.is_available()
    cloning_ok = available and voice_synthesizer.has_custom_weights()
    active_voice = "custom" if (has_custom and cloning_ok) else cfg.tts_default_voice
    return VoiceStatusResponse(
        available=available,
        voice_cloning_enabled=cloning_ok,
        has_custom_voice=has_custom,
        custom_voice_name=custom_name,
        active_voice=active_voice,
        catalog_voices=list(CATALOG_VOICES),
        error=error,
    )


@router.get("/voice/status", response_model=VoiceStatusResponse)
async def get_voice_status() -> VoiceStatusResponse:
    cfg = get_settings()
    return await asyncio.to_thread(_build_voice_status, cfg)


@router.post("/voice/reference", response_model=VoiceStatusResponse)
async def upload_voice_reference(file: UploadFile = File(...)) -> VoiceStatusResponse:
    cfg = get_settings()
    filename = file.filename or "voice.mp3"
    allowed = (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".webm")
    if not filename.lower().endswith(allowed):
        raise HTTPException(
            status_code=400, detail=f"Supported audio formats: {', '.join(allowed)}"
        )

    max_bytes = cfg.tts_max_voice_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"Audio exceeds max size of {cfg.tts_max_voice_mb} MB"
        )
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    try:
        wav_bytes = await asyncio.to_thread(decode_audio_to_wav, raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}") from exc

    wav_path, meta_path = _voice_files(cfg)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(wav_bytes)
    meta_path.write_text(json.dumps({"filename": Path(filename).name}), encoding="utf-8")
    voice_synthesizer.invalidate_custom_cache()

    status = await asyncio.to_thread(_build_voice_status, cfg)
    if status.available and not status.voice_cloning_enabled:
        status.error = (
            "Audio saved, but custom voice cloning weights are locked on HuggingFace. "
            "Accept terms at https://huggingface.co/kyutai/pocket-tts and run "
            "`.venv/bin/hf auth login`, or select one of the built-in voices."
        )
    return status


@router.delete("/voice/reference", status_code=204)
async def delete_voice_reference() -> None:
    cfg = get_settings()
    wav_path, meta_path = _voice_files(cfg)
    wav_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    voice_synthesizer.invalidate_custom_cache()


@router.post("/voice/speak")
async def speak_answer(request: SpeakRequest) -> Response:
    cfg = get_settings()
    if not voice_synthesizer.is_available():
        raise HTTPException(
            status_code=503,
            detail="Local Pocket TTS engine is not installed in this Python environment",
        )

    wav_path, _ = _voice_files(cfg)
    chosen_voice = request.voice or ("custom" if wav_path.exists() else cfg.tts_default_voice)
    try:
        audio_bytes = await asyncio.to_thread(
            voice_synthesizer.synthesize_wav,
            request.text,
            chosen_voice,
            wav_path if wav_path.exists() else None,
        )
    except VoiceCloningUnavailableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(content=audio_bytes, media_type="audio/wav")


app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "codegraph-backend"}


@app.get("/")
async def root() -> dict[str, str]:
    return {"name": "CodeGraph", "version": "0.1.0", "docs": "/docs"}
