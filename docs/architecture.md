# CodeGraph Architecture

CodeGraph is structured as a **modular monolith**: a single FastAPI backend with cleanly separated internal packages, local SQLite + FAISS + NetworkX persistence, and a React + TypeScript + `3d-force-graph` frontend.

## Component Overview

```text
React + TypeScript UI (Sidebar · Chat / 3D+2D Graph · Source Inspector)
        │  HTTP / JSON (/api/v1)
        ▼
FastAPI Service (app/main.py, app/api/routes.py)
  ├── Core (app/core/): Pydantic Settings (.env) + structlog
  ├── Ingestion (app/ingestion/): discovery, ignore rules, safe ZIP extraction, inventory
  ├── Parsing (app/parsing/): Python AST parser (CodeParser protocol, no code execution)
  ├── Chunking (app/chunking/): function, method, class, module, doc-section, fallback chunks
  ├── Embeddings (app/embeddings/): EmbeddingProvider (CPU SentenceTransformers + Hash)
  ├── Indexing (app/indexing/): FAISSIndex (Flat/IVF/HNSW + .meta.json validation) + Indexer
  ├── Retrieval (app/retrieval/):
  │     ├── HybridRetriever (BM25 + FAISS, RRF/linear fusion, SearchFilters)
  │     ├── CodeGraph (NetworkX: CONTAINS, IMPORTS, CALLS, INHERITS, TESTS + bounded BFS)
  │     └── RetrievalOrchestrator (seed search + reranking + graph expansion + diagnostics)
  ├── Generation (app/generation/): token-budgeted context, provider-neutral LLM, citation verifier
  └── Storage (app/storage.py): SQLite (repositories, chunks, indexing_jobs)
```

## Core Identifiers & Provenance

| Identifier | Purpose |
|---|---|
| `repository_id` | Stable 8-char ID for a registered repository |
| `revision_id` | Git commit hash or deterministic SHA256 `content_fingerprint` |
| `file_path` | Repository-relative POSIX path |
| `symbol_name` | Function, method, class, module, or doc section name |
| `chunk_id` | Deterministic SHA256 prefix over `(file_path, symbol_name, content)` |

Every retrieved chunk and citation carries `repository_id`, `revision_id`, `file_path`, `line_start`, `line_end`, and `source_reason`.

## Security & Privacy Boundaries

1. **No arbitrary code execution**: Parsing uses Python's `ast.parse` only; repository files are never imported or executed.
2. **ZIP upload safeguards**: `safe_extract_zip` rejects `..` traversal, absolute paths, drive letters, symlinks, excessive nesting depth, excessive file count, and expanded archive bombs before moving from staging.
3. **Path containment**: Local paths can be constrained via `CODEGRAPH_PERMITTED_ROOTS`, system directories (`/etc`, `/proc`, `/sys`, `/dev`, `/root`, `/boot`) are rejected, and `/file` validates `target.is_relative_to(repo_root)`.
4. **Secret & artifact exclusion**: `.env*`, `*.pem`, `*.key`, `secrets*`, `credentials*`, `.git`, virtualenvs, caches, and build directories are ignored by default.
5. **Explicit external data flow**: `CODEGRAPH_LLM_PROVIDER` defaults to `mock` (100% local/offline). Source snippets are only sent to an LLM endpoint if the user configures `openai_compatible` and `CODEGRAPH_LLM_BASE_URL`.
6. **Clean deletion**: `DELETE /api/v1/repositories/{id}` deletes SQLite rows (chunks + jobs + repo), `.faiss`/`.ids.pkl`/`.meta.json`/`.graph.json` files, and extracted ZIP directories.
