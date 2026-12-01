"""CLI for CodeGraph (inventory, chunk inspection, indexing, search, graph, RAG)."""

import asyncio
import uuid
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .chunking import chunk_repository
from .core import get_settings
from .embeddings import create_embedding_provider
from .generation import GenerationConfig, create_rag_pipeline
from .indexing import Indexer
from .ingestion import build_inventory
from .retrieval import build_code_graph, build_code_graph_from_storage
from .storage import Storage

app = typer.Typer(help="CodeGraph - Codebase Intelligence Platform")
console = Console()
storage = Storage()


def _index_path_for(repo_id: str) -> Path:
    base = get_settings().resolved_indices_dir / repo_id
    base.parent.mkdir(parents=True, exist_ok=True)
    return base


@app.command()
def add(
    path: str = typer.Argument(..., help="Path to repository"),
    name: str | None = typer.Option(None, "--name", "-n", help="Repository name"),
    revision: str | None = typer.Option(None, "--revision", "-r", help="Git revision"),
) -> None:
    """Add a repository to CodeGraph."""
    repo_path = Path(path).resolve()
    if not repo_path.exists():
        console.print(f"[red]Path not found: {path}[/red]")
        raise typer.Exit(1)
    if not repo_path.is_dir():
        console.print("[red]Path must be a directory[/red]")
        raise typer.Exit(1)

    repo_id = str(uuid.uuid4())[:8]
    repo_name = name or repo_path.name
    inventory = build_inventory(repo_path)

    if revision is None:
        git_dir = repo_path / ".git"
        if git_dir.exists():
            try:
                revision = (repo_path / ".git" / "HEAD").read_text().strip()[:12]
            except Exception:
                revision = inventory.content_fingerprint
        else:
            revision = inventory.content_fingerprint or "snapshot"

    repo_data: dict[str, Any] = {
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
    console.print(f"[green]Added repository:[/green] {repo_id} ({repo_name})")
    console.print(f"  Path: {repo_path} | Revision: {revision} | Files: {inventory.total_files}")


@app.command(name="inspect-chunks")
def inspect_chunks(
    path: str = typer.Argument(..., help="Path to repository"),
    limit: int = typer.Option(20, "--limit", "-n", help="Max chunks to preview"),
    max_lines: int = typer.Option(100, "--max-lines", help="Max fallback lines per chunk"),
) -> None:
    """Inspect code-aware chunks and provenance before embedding (M3)."""
    repo_path = Path(path).resolve()
    if not repo_path.is_dir():
        console.print(f"[red]Not a directory: {path}[/red]")
        raise typer.Exit(1)

    chunks = chunk_repository(
        repo_path,
        repo_id="preview",
        revision_id="preview",
        max_fallback_lines=max_lines,
    )
    table = Table(title=f"Chunk Inspection ({len(chunks)} total chunks)")
    table.add_column("Chunk ID", style="cyan")
    table.add_column("Type")
    table.add_column("File")
    table.add_column("Symbol")
    table.add_column("Lines")
    table.add_column("Chars", justify="right")

    for chunk in chunks[:limit]:
        table.add_row(
            chunk.id,
            chunk.metadata.chunk_type.value,
            chunk.metadata.file_path,
            chunk.metadata.symbol_name or "-",
            f"{chunk.metadata.line_start}-{chunk.metadata.line_end}",
            str(len(chunk.content)),
        )
    console.print(table)


@app.command(name="list")
def list_repos() -> None:
    """List all repositories."""
    repos = storage.list_repositories()
    if not repos:
        console.print("[yellow]No repositories found[/yellow]")
        return

    table = Table(title="CodeGraph Repositories")
    table.add_column("ID", style="cyan")
    table.add_column("Name")
    table.add_column("Revision")
    table.add_column("Status", style="bold")
    table.add_column("Files", justify="right")
    table.add_column("Chunks", justify="right")

    for repo in repos:
        table.add_row(
            repo["id"],
            repo["name"],
            repo["revision"],
            repo["status"],
            str(repo["total_files"]),
            str(repo.get("total_chunks", 0)),
        )
    console.print(table)


@app.command()
def delete(repo_id: str = typer.Argument(..., help="Repository ID")) -> None:
    """Delete a repository."""
    if not storage.get_repository(repo_id):
        console.print(f"[red]Repository not found: {repo_id}[/red]")
        raise typer.Exit(1)
    storage.delete_repository(repo_id)
    console.print(f"[green]Deleted repository: {repo_id}[/green]")


@app.command()
def index(
    repo_id: str = typer.Argument(..., help="Repository ID"),
    index_type: str = typer.Option("flat", "--type", "-t", help="FAISS index type"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index if already indexed"),
) -> None:
    """Index a repository synchronously on CPU."""
    repo = storage.get_repository(repo_id)
    if not repo:
        console.print(f"[red]Repository not found: {repo_id}[/red]")
        raise typer.Exit(1)
    if repo["status"] == "indexed" and not force:
        console.print("[yellow]Already indexed. Use --force to re-index.[/yellow]")
        return

    settings = get_settings()
    storage.update_repository_status(repo_id, "indexing")
    try:
        embedding_provider = create_embedding_provider(
            settings.embedding_provider,
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
        index_path = _index_path_for(repo_id)
        indexer = Indexer(
            repo_id=repo_id,
            revision_id=repo["revision"],
            repo_root=Path(repo["path"]),
            embedding_provider=embedding_provider,
            index_path=index_path,
            index_type=index_type,
            storage=storage,
        )
        total_chunks = indexer.index_repository()
        graph = build_code_graph_from_storage(storage, repo_id)
        graph.save(index_path.with_suffix(".graph.json"))
        storage.update_repository_status(repo_id, "indexed", total_chunks)
        console.print(f"[green]Indexed {total_chunks} chunks[/green]")
    except Exception as exc:
        storage.update_repository_status(repo_id, "error", 0, str(exc))
        console.print(f"[red]Indexing failed: {exc}[/red]")
        raise typer.Exit(1) from exc


@app.command()
def graph(
    repo_id: str = typer.Argument(..., help="Repository ID"),
    symbol: str | None = typer.Option(None, "--symbol", "-s", help="Filter by symbol name"),
) -> None:
    """Inspect parsed code relationship graph for an indexed repository (M6)."""
    repo = storage.get_repository(repo_id)
    if not repo:
        console.print(f"[red]Repository not found: {repo_id}[/red]")
        raise typer.Exit(1)

    chunks_data = storage.get_chunks_by_repository(repo_id)
    if not chunks_data:
        chunks = chunk_repository(Path(repo["path"]), repo_id, repo["revision"])
        code_graph = build_code_graph(chunks)
    else:
        code_graph = build_code_graph_from_storage(storage, repo_id)

    data = code_graph.to_dict()
    console.print(f"Nodes: {len(data['nodes'])} | Edges: {len(data['edges'])}")
    node_map = {n["id"]: n for n in data["nodes"]}
    for edge in data["edges"][:30]:
        src = node_map.get(edge["source"], {})
        dst = node_map.get(edge["target"], {})
        src_sym = str(src.get("symbol_name", ""))
        dst_sym = str(dst.get("symbol_name", ""))
        if symbol and symbol not in src_sym and symbol not in dst_sym:
            continue
        conf = edge.get("confidence", 1.0)
        etype = edge.get("edge_type")
        console.print(
            f"  {src.get('symbol_name')} --[{etype} ({conf:.2f})]--> {dst.get('symbol_name')}"
        )


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    repo_id: str = typer.Argument(..., help="Repository ID"),
    k: int = typer.Option(10, "--top", "-k", help="Chunks to retrieve"),
    alpha: float = typer.Option(0.5, "--alpha", "-a", help="Hybrid weight (0=BM25, 1=vector)"),
    llm_provider: str | None = typer.Option(None, "--llm", help="LLM provider override"),
) -> None:
    """Ask a grounded question about an indexed repository."""
    repo = storage.get_repository(repo_id)
    if not repo:
        console.print(f"[red]Repository not found: {repo_id}[/red]")
        raise typer.Exit(1)
    if repo["status"] != "indexed":
        console.print(f"[red]Repository not indexed. Status: {repo['status']}[/red]")
        raise typer.Exit(1)

    settings = get_settings()
    embedding_provider = create_embedding_provider(
        settings.embedding_provider,
        model_name=settings.embedding_model,
        device=settings.embedding_device,
    )
    pipeline = create_rag_pipeline(
        repository_id=repo_id,
        storage=storage,
        index_path=_index_path_for(repo_id),
        embedding_provider=embedding_provider,
        llm_provider_type=llm_provider or settings.llm_provider,
    )
    response = asyncio.run(
        pipeline.query(question=question, k=k, alpha=alpha, generation_config=GenerationConfig())
    )
    console.print(Panel(response.answer, title="Answer", border_style="green"))


if __name__ == "__main__":
    app()
