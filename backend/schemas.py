"""Pydantic request and response models for CodeGraph API."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "vector", "bm25"]
FusionMethod = Literal["rrf", "linear"]


class RepositoryCreate(BaseModel):
    path: str = Field(..., description="Path to local repository root")
    name: str | None = None
    revision: str | None = None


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


class ChatTurnResponse(BaseModel):
    id: str
    repository_id: str
    question: str
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    evidence: list[EvidenceItemResponse] = Field(default_factory=list)
    chunks_used: int = 0
    revision_id: str = ""
    abstained: bool = False
    created_at: str = ""


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000)
    voice: str | None = None


class VoiceStatusResponse(BaseModel):
    available: bool
    voice_cloning_enabled: bool
    has_custom_voice: bool
    custom_voice_name: str | None = None
    active_voice: str
    catalog_voices: list[str] = Field(default_factory=list)
    error: str | None = None
