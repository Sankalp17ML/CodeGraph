"""FastAPI routes for CodeGraph backend."""

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from ..core import Settings, get_logger, get_settings
from ..embeddings import EmbeddingProvider, create_embedding_provider
from ..generation import GenerationConfig, RAGPipeline, create_rag_pipeline
from ..indexing import Indexer
from ..ingestion import UnsafeArchiveError, build_inventory, safe_extract_zip
from ..retrieval import (
    CodeGraph,
    FusionMethod,
    HybridRetriever,
    RetrievalMode,
    SearchFilters,
    build_code_graph_from_storage,
    create_hybrid_retriever,
)
from ..storage import Storage

logger = get_logger(__name__)
router = APIRouter()

_FORBIDDEN_PREFIXES = ("/etc", "/proc", "/sys", "/dev", "/root", "/boot")

# Runtime state (overridable in tests via dependency/module attributes)
storage = Storage()
indexers: dict[str, Indexer] = {}
retrievers: dict[str, HybridRetriever] = {}
graphs: dict[str, CodeGraph] = {}
rag_pipelines: dict[str, RAGPipeline] = {}


def _get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "sentence_transformer":
        return create_embedding_provider(
            "sentence_transformer",
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
    return create_embedding_provider(settings.embedding_provider)


def _index_base_path(repo_id: str, settings: Settings) -> Path:
    base = settings.resolved_indices_dir / repo_id
    base.parent.mkdir(parents=True, exist_ok=True)
    return base


def _validate_local_repo_path(raw_path: str, settings: Settings) -> Path:
    repo_path = Path(raw_path).expanduser().resolve()
    path_str = str(repo_path)
    for prefix in _FORBIDDEN_PREFIXES:
        if path_str == prefix or path_str.startswith(prefix + "/"):
            raise HTTPException(status_code=403, detail="Access to system path is not permitted")

    permitted = settings.permitted_root_paths
    if permitted and not any(repo_path.is_relative_to(root) for root in permitted):
        raise HTTPException(
            status_code=403,
            detail="Path is outside configured permitted repository roots",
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


# --- Pydantic Schemas ---


class RepositoryCreate(BaseModel):
    path: str = Field(..., description="Path to local repository root")
    name: str | None = Field(None, description="Optional repository display name")
    revision: str | None = Field(None, description="Optional revision or commit hash")


class RepositoryResponse(BaseModel):
    id: str
    name: str
    path: str
    revision: str
    status: str
    total_files: int
    total_chunks: int = 0
    ignored_files_count: int = 0
    languages: dict[str, int] = Field(default_factory=dict)
    source_type: str = "local"
    error: str | None = None


class FileEntryResponse(BaseModel):
    path: str
    extension: str
    language: str
    size_bytes: int
    line_count: int


class FileListResponse(BaseModel):
    repository_id: str
    files: list[FileEntryResponse]
    total: int
    ignored_files_count: int


class FileContentResponse(BaseModel):
    repository_id: str
    revision: str
    path: str
    language: str
    line_count: int
    content: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    repository_id: str | None = None
    k: int = Field(10, ge=1, le=50)
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    mode: RetrievalMode = "hybrid"
    fusion: FusionMethod = "rrf"
    path_prefix: str | None = None
    language: str | None = None
    symbol_type: str | None = None


class SearchResult(BaseModel):
    chunk_id: str
    content: str
    file_path: str
    symbol_name: str | None
    symbol_type: str | None
    chunk_type: str
    line_start: int
    line_end: int
    score: float
    repository_id: str
    signals: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResult]
    total: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    repository_id: str
    k: int = Field(10, ge=1, le=30)
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    mode: RetrievalMode = "hybrid"
    fusion: FusionMethod = "rrf"
    expand_graph: bool = True
    rerank: bool = True
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(2048, ge=64, le=8192)


class CitationResponse(BaseModel):
    chunk_id: str
    file_path: str
    symbol: str | None
    lines: str
    line_start: int = 0
    line_end: int = 0
    revision_id: str = ""
    valid: bool


class EvidenceItemResponse(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str | None
    symbol_type: str | None
    chunk_type: str
    line_start: int
    line_end: int
    score: float
    source_reason: str
    is_graph_expanded: bool
    content: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    chunks_used: int
    evidence: list[EvidenceItemResponse] = Field(default_factory=list)
    query: str
    repository_id: str
    revision_id: str = ""
    abstained: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict)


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


# --- Repository Endpoints ---


@router.post("/repositories", response_model=RepositoryResponse, status_code=201)
async def create_repository(repo: RepositoryCreate) -> RepositoryResponse:
    """Register a local repository directory."""
    settings = get_settings()
    repo_path = _validate_local_repo_path(repo.path, settings)

    repo_id = str(uuid.uuid4())[:8]
    repo_name = repo.name or repo_path.name
    inventory = build_inventory(repo_path, max_file_size=settings.max_file_size_bytes)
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
    """Upload and safely extract a repository ZIP archive."""
    settings = get_settings()
    filename = file.filename or "repository.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip archives are supported")

    max_zip_bytes = settings.max_zip_size_mb * 1024 * 1024
    repo_id = str(uuid.uuid4())[:8]
    uploads_dir = settings.resolved_uploads_dir
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest_dir = (uploads_dir / repo_id).resolve()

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
                        detail=f"ZIP exceeds max size of {settings.max_zip_size_mb} MB",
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
            max_expanded_bytes=settings.max_zip_expanded_mb * 1024 * 1024,
            max_files=settings.max_zip_files,
            max_depth=settings.max_zip_depth,
        )
    except UnsafeArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    inventory = build_inventory(dest_dir, max_file_size=settings.max_file_size_bytes)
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
    """List all registered repositories."""
    return [_repo_to_response(repo) for repo in storage.list_repositories()]


@router.get("/repositories/{repo_id}", response_model=RepositoryResponse)
async def get_repository(repo_id: str) -> RepositoryResponse:
    """Get repository details."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    return _repo_to_response(repo)


@router.delete("/repositories/{repo_id}", status_code=204)
async def delete_repository(repo_id: str) -> None:
    """Delete repository metadata, vector indexes, graph files, and uploaded snapshots."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    indexers.pop(repo_id, None)
    retrievers.pop(repo_id, None)
    graphs.pop(repo_id, None)
    rag_pipelines.pop(repo_id, None)

    settings = get_settings()
    base = _index_base_path(repo_id, settings)
    for suffix in (".faiss", ".ids.pkl", ".meta.json", ".graph.json"):
        base.with_suffix(suffix).unlink(missing_ok=True)

    if repo.get("source_type") == "zip":
        repo_path = Path(repo["path"]).resolve()
        uploads_dir = settings.resolved_uploads_dir.resolve()
        if repo_path.is_relative_to(uploads_dir) and repo_path.exists():
            shutil.rmtree(repo_path, ignore_errors=True)

    storage.delete_repository(repo_id)
    logger.info("repository_deleted", repo_id=repo_id)


# --- File Tree & Source Viewer Endpoints ---


@router.get("/repositories/{repo_id}/files", response_model=FileListResponse)
async def list_repository_files(
    repo_id: str,
    language: str | None = Query(None),
    search: str | None = Query(None),
) -> FileListResponse:
    """List discovered files inside a repository."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    repo_root = Path(repo["path"])
    if not repo_root.exists():
        raise HTTPException(status_code=404, detail="Repository directory no longer exists")

    inventory = build_inventory(repo_root, max_file_size=get_settings().max_file_size_bytes)
    entries = []
    for f in inventory.files:
        if language and f.language != language:
            continue
        if search and search.lower() not in f.path.lower():
            continue
        entries.append(
            FileEntryResponse(
                path=f.path,
                extension=f.extension,
                language=f.language,
                size_bytes=f.size_bytes,
                line_count=f.line_count,
            )
        )
    return FileListResponse(
        repository_id=repo_id,
        files=entries,
        total=len(entries),
        ignored_files_count=inventory.ignored_files_count,
    )


@router.get("/repositories/{repo_id}/file", response_model=FileContentResponse)
async def read_repository_file(
    repo_id: str,
    path: str = Query(..., min_length=1),
) -> FileContentResponse:
    """Read a source file inside the repository root safely."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    repo_root = Path(repo["path"]).resolve()
    target = (repo_root / path).resolve()
    if not target.is_relative_to(repo_root):
        raise HTTPException(status_code=403, detail="Path escapes repository root")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    settings = get_settings()
    if target.stat().st_size > settings.max_file_size_bytes:
        raise HTTPException(status_code=413, detail="File exceeds inspectable size limit")

    content = target.read_text(encoding="utf-8", errors="replace")
    from ..ingestion import guess_language

    return FileContentResponse(
        repository_id=repo_id,
        revision=repo["revision"],
        path=str(target.relative_to(repo_root)),
        language=guess_language(target),
        line_count=len(content.splitlines()),
        content=content,
    )


# --- Indexing Endpoints ---


def _index_repository_task(repo_id: str, job_id: str) -> None:
    """Background indexing worker creating chunks, FAISS index, and CodeGraph."""
    settings = get_settings()
    repo = storage.get_repository(repo_id)
    if not repo:
        storage.update_job(job_id, "error", error="Repository not found", finished=True)
        return

    storage.update_repository_status(repo_id, "indexing", 0, None)
    storage.update_job(job_id, "running")

    try:
        repo_path = Path(repo["path"])
        embedding_provider = _get_embedding_provider(settings)
        index_path = _index_base_path(repo_id, settings)

        indexer = Indexer(
            repo_id=repo_id,
            revision_id=repo["revision"],
            repo_root=repo_path,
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
    """Trigger asynchronous repository indexing."""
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
    """Get current indexing status and latest job metadata."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    job = storage.get_latest_job(repo_id)
    return {
        "repository_id": repo_id,
        "status": repo["status"],
        "total_chunks": int(repo.get("total_chunks", 0)),
        "error": repo.get("error"),
        "job": job,
    }


# --- Graph Endpoints ---


def _load_or_build_graph(repo_id: str) -> CodeGraph:
    if repo_id in graphs:
        return graphs[repo_id]
    graph_path = _index_base_path(repo_id, get_settings()).with_suffix(".graph.json")
    if graph_path.exists():
        graph = CodeGraph.load(graph_path)
    else:
        graph = build_code_graph_from_storage(storage, repo_id)
    graphs[repo_id] = graph
    return graph


@router.get("/repositories/{repo_id}/graph")
async def get_repository_graph(
    repo_id: str,
    node_id: str | None = Query(None, description="Focus node ID"),
    edge_type: str | None = Query(None, description="Filter by edge type"),
    depth: int = Query(2, ge=1, le=4),
    max_nodes: int = Query(150, ge=1, le=500),
    search: str | None = Query(None, description="Symbol or path substring filter"),
) -> dict[str, Any]:
    """Return code relationship graph nodes and edges with optional focus/filtering."""
    repo = storage.get_repository(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repo["status"] != "indexed":
        raise HTTPException(status_code=400, detail="Repository is not indexed")

    graph = _load_or_build_graph(repo_id)
    raw = graph.to_dict(include_content=False)
    nodes = raw["nodes"]
    edges = raw["edges"]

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
    filtered_edges = []
    for e in edges:
        if e["source"] not in node_id_set or e["target"] not in node_id_set:
            continue
        if allowed_edge_types:
            edge_types = {str(t).upper() for t in e.get("edge_types", [e.get("edge_type", "")])}
            if not (edge_types & allowed_edge_types):
                continue
        filtered_edges.append(e)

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
    """Return node details, source snippet, and inbound/outbound edges."""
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


# --- Search & RAG Query Endpoints ---


def _get_or_load_retriever(repo_id: str) -> HybridRetriever:
    if repo_id in retrievers:
        return retrievers[repo_id]
    settings = get_settings()
    embedding_provider = _get_embedding_provider(settings)
    retriever = create_hybrid_retriever(
        repository_id=repo_id,
        storage=storage,
        index_path=_index_base_path(repo_id, settings),
        embedding_provider=embedding_provider,
    )
    retrievers[repo_id] = retriever
    return retriever


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    """Search across indexed repositories using vector, BM25, or hybrid retrieval."""
    repo_ids = (
        [request.repository_id]
        if request.repository_id
        else [r["id"] for r in storage.list_repositories() if r["status"] == "indexed"]
    )
    all_results: list[SearchResult] = []
    filters = SearchFilters(
        path_prefix=request.path_prefix,
        language=request.language,
        symbol_type=request.symbol_type,
    )

    for repo_id in repo_ids:
        repo = storage.get_repository(repo_id)
        if not repo or repo["status"] != "indexed":
            continue
        retriever = _get_or_load_retriever(repo_id)
        results = retriever.search(
            query=request.query,
            k=request.k,
            alpha=request.alpha,
            mode=request.mode,
            fusion=request.fusion,
            filters=filters,
        )
        for chunk_id, score, meta in results:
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
    """Run grounded RAG query against an indexed repository."""
    repo = storage.get_repository(request.repository_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repo["status"] != "indexed":
        raise HTTPException(
            status_code=400, detail=f"Repository not indexed. Status: {repo['status']}"
        )

    settings = get_settings()
    if request.repository_id not in rag_pipelines:
        embedding_provider = _get_embedding_provider(settings)
        rag_pipelines[request.repository_id] = create_rag_pipeline(
            repository_id=request.repository_id,
            storage=storage,
            index_path=_index_base_path(request.repository_id, settings),
            embedding_provider=embedding_provider,
            llm_provider_type=settings.llm_provider,
        )

    pipeline = rag_pipelines[request.repository_id]
    gen_config = GenerationConfig(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    response = await pipeline.query(
        question=request.question,
        k=request.k,
        alpha=request.alpha,
        mode=request.mode,
        fusion=request.fusion,
        expand_graph=request.expand_graph,
        rerank=request.rerank,
        generation_config=gen_config,
    )

    return QueryResponse(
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
