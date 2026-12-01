"""CodeGraph Backend - FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router as api_router
from .core import configure_logging, get_settings

settings = get_settings()
configure_logging(settings.log_level)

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

app.include_router(api_router, prefix="/api/v1")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "codegraph-backend"}


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "name": "CodeGraph",
        "version": "0.1.0",
        "docs": "/docs",
    }
