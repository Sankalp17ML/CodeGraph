"""Configuration and structured logging for CodeGraph."""

import logging
import sys
from functools import lru_cache
from pathlib import Path

import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Typed configuration loaded from environment variables with CPU-first defaults."""

    model_config = SettingsConfigDict(
        env_prefix="CODEGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default=_DEFAULT_PROJECT_ROOT)
    data_dir: Path = Field(default=_DEFAULT_PROJECT_ROOT / "data")
    db_path: Path | None = None
    indexes_dir: Path | None = None
    repositories_dir: Path | None = None
    voice_dir: Path | None = None

    tts_default_voice: str = "alba"
    tts_max_voice_mb: int = 15

    embedding_provider: str = "sentence_transformer"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    llm_provider: str = "mock"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5-coder:7b"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 60.0

    permitted_roots: str = ""
    max_zip_size_mb: int = 50
    max_zip_expanded_mb: int = 200
    max_zip_files: int = 5000
    max_zip_depth: int = 12
    max_file_size_bytes: int = 10 * 1024 * 1024

    default_top_k: int = 10
    max_context_tokens: int = 3500
    graph_max_hops: int = 2
    graph_max_expansion_nodes: int = 12

    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path or (self.data_dir / "codegraph.db")

    @property
    def resolved_indexes_dir(self) -> Path:
        return self.indexes_dir or (self.data_dir / "indexes")

    @property
    def resolved_repositories_dir(self) -> Path:
        return self.repositories_dir or (self.data_dir / "repositories")

    @property
    def resolved_voice_dir(self) -> Path:
        return self.voice_dir or (self.data_dir / "voice")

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


def configure_logging(level: str = "INFO") -> None:
    """Configure stdlib and structlog for clean, secret-safe structured logs."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=numeric_level, force=True)

    if sys.stdout.isatty():
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a structured logger bound to module name."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]
