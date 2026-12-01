"""Application settings loaded from environment variables with safe CPU-first defaults."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Default project root is two levels above backend/app/core/config.py -> codegraph/
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed configuration for CodeGraph backend."""

    model_config = SettingsConfigDict(
        env_prefix="CODEGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = Field(default=_DEFAULT_PROJECT_ROOT)
    data_dir: Path = Field(default=_DEFAULT_PROJECT_ROOT / ".codegraph")
    db_path: Path | None = None
    indices_dir: Path | None = None
    uploads_dir: Path | None = None

    # Embeddings (CPU-first)
    embedding_provider: str = "sentence_transformer"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    # LLM adapter (safe offline mock by default; configurable OpenAI-compatible HTTP endpoint)
    llm_provider: str = "mock"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5-coder:7b"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 60.0

    # Security & ingestion limits
    permitted_roots: str = ""
    max_zip_size_mb: int = 50
    max_zip_expanded_mb: int = 200
    max_zip_files: int = 5000
    max_zip_depth: int = 12
    max_file_size_bytes: int = 10 * 1024 * 1024

    # Retrieval & generation limits
    default_top_k: int = 10
    max_context_tokens: int = 3500
    graph_max_hops: int = 2
    graph_max_expansion_nodes: int = 12

    # Logging & API
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path or (self.data_dir / "codegraph.db")

    @property
    def resolved_indices_dir(self) -> Path:
        return self.indices_dir or (self.data_dir / "indices")

    @property
    def resolved_uploads_dir(self) -> Path:
        return self.uploads_dir or (self.data_dir / "uploads")

    @property
    def permitted_root_paths(self) -> list[Path]:
        if not self.permitted_roots.strip():
            return []
        return [Path(p.strip()).resolve() for p in self.permitted_roots.split(",") if p.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
