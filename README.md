# CodeGraph

An AI-powered, CPU-first **codebase intelligence platform** combining code-aware ingestion, hybrid retrieval (FAISS + BM25 with Reciprocal Rank Fusion), a NetworkX code-relationship graph, verifiable source citations, and an interactive React + 3D knowledge graph UI.

> Built to prioritize retrieval quality, source provenance, security boundaries, and measurable evaluation over thin LLM wrapping.

---

## Core Features

- **Safe Repository Ingestion**: Register permitted local directories or upload `.zip` archives with path-traversal, symlink, file-count, depth, and archive-bomb safeguards. Default ignore rules skip `.git`, virtualenvs, caches, build outputs, and secrets (`.env*`, `*.pem`, `*.key`, `credentials*`).
- **Code-Aware Parsing & Chunking**: Non-executing Python AST parser extracting modules, imports, classes, base classes, functions, methods, signatures, docstrings, call targets, and line spans; section-aware Markdown chunking; deterministic line-window fallback for other files.
- **CPU-First Vector + Lexical Hybrid Retrieval**: Local `sentence-transformers/all-MiniLM-L6-v2` embeddings in `FAISSIndex` (with `.meta.json` model/dimension validation) fused with code-tokenized `BM25Okapi` via **Reciprocal Rank Fusion (RRF)** and metadata filters (`path_prefix`, `language`, `symbol_type`).
- **Code Relationship Graph**: NetworkX directed graph with typed edges (`CONTAINS`, `IMPORTS`, `CALLS`, `INHERITS`, `TESTS`), confidence/provenance labels, caller/callee/import-path queries, and bounded BFS expansion.
- **Grounded Generation & Citation Verification**: Token-budgeted context assembly, provider-neutral LLM adapter (`mock` offline default + configurable `openai_compatible` HTTP endpoint), abstention when evidence is insufficient, and strict citation verification against retrieved chunks and revision IDs.
- **3-Pane Web Workbench**:
  - **Left Sidebar**: Repository selector, local path / ZIP upload, indexing status, language filters, and searchable file tree.
  - **Center Workspace**: Grounded Q&A chat with selection diagnostics + switchable **3D Knowledge Graph** (`3d-force-graph`) and **2D/List Fallback** with search, edge-type filters, and hop-depth focus mode.
  - **Right Inspector**: Line-numbered source viewer highlighting cited line ranges and clickable inbound/outbound symbol relationships.

---

## Architecture

See [docs/architecture.md](docs/architecture.md), [ADR-001](docs/decisions/ADR-001-tech-stack-and-retrieval.md), and [learning notes](docs/notes/rag-fundamentals.md).

```text
React + TypeScript (3-Pane Workbench & 3d-force-graph)
        │  HTTP / JSON (/api/v1)
        ▼
FastAPI Modular Monolith
  ├── Ingestion & Safe ZIP Extraction
  ├── Python AST Parser & Code/Doc Chunkers
  ├── CPU SentenceTransformers + FAISS + BM25 (RRF)
  ├── NetworkX Code Graph & Retrieval Orchestrator
  ├── Provider-Neutral Grounded LLM & Citation Verifier
  └── SQLite Persistence (repositories, chunks, indexing_jobs)
```

---

## Quickstart (Local Development)

### 1. Configure Environment

```bash
cp .env.example .env
# By default, embeddings run on CPU and LLM uses offline 'mock' mode.
# To connect Ollama / OpenAI-compatible endpoint, set CODEGRAPH_LLM_PROVIDER=openai_compatible
```

### 2. Backend

```bash
cd backend
pip install -e ".[dev]"

# Run FastAPI server
uvicorn app.main:app --reload --port 8000
```

CLI examples (from `backend/`):

```bash
codegraph inspect-chunks data/fixtures/sample_repo
codegraph add data/fixtures/sample_repo --name sample
codegraph index <repo_id>
codegraph graph <repo_id>
codegraph query "How does login authenticate users?" <repo_id>
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to `http://localhost:8000`.

### 4. Docker

```bash
docker compose up --build
```

- Frontend: `http://localhost:3000`
- Backend OpenAPI docs: `http://localhost:8000/docs`

---

## Tests & Quality Checks

```bash
# Backend lint, typecheck, and pytest suite (unit + archive security + graph + API E2E + eval)
cd backend
ruff check app
mypy app
pytest

# Frontend tests and production build
cd ../frontend
npm test
npm run build
```

---

## Reproducible Evaluation Results

Measured via `PYTHONPATH=backend python3 scripts/run_eval.py` on `backend/data/fixtures/sample_repo` (`40` chunks, `sentence-transformers/all-MiniLM-L6-v2` on CPU, `k = 5`, `2026-12-01`). Full details in [docs/evaluation/report.md](docs/evaluation/report.md).

| Retrieval Mode | Fusion | Recall@5 | Precision@5 | MRR | nDCG@5 | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| `vector` | `-` | `0.9524` | `0.2857` | `0.9286` | `0.9078` | `10.41` |
| `bm25` | `-` | `0.8810` | `0.3048` | `0.9048` | `0.9362` | `0.17` |
| `hybrid` | `linear` | `0.8095` | `0.2571` | `1.0000` | `0.9461` | `9.79` |
| `hybrid` | `rrf` | `0.8810` | `0.2857` | `1.0000` | `0.9712` | `9.92` |

- **Abstention accuracy (mock grounded mode)**: `1.0000` (`8/8` queries)
- **Citation verification rate**: `1.0000` (`21/21` citations resolved to exact chunks & revision)

---

## Data Storage & Privacy Disclosure

- **Stored locally**: Repository metadata, extracted chunks, SQLite `indexing_jobs`, FAISS `.faiss`/`.ids.pkl`/`.meta.json` vectors, `.graph.json` relationship graphs, and uploaded ZIP snapshots under `.codegraph/`.
- **External providers**: No source code leaves the machine when `CODEGRAPH_LLM_PROVIDER=mock` or when pointing `CODEGRAPH_LLM_BASE_URL` at a local endpoint (e.g., Ollama). Source snippets included in prompt context are sent to `CODEGRAPH_LLM_BASE_URL` only when `openai_compatible` is explicitly enabled.

---

## Known Limitations & Future Work

- **Language parsing**: AST-level symbol and call-graph extraction currently targets Python; other languages use documentation or line-window chunking until Tree-sitter extractors are wired per language.
- **Indexing granularity**: Re-indexing rebuilds the repository's FAISS index and NetworkX graph cleanly rather than performing symbol-level incremental deltas.
- **Static call resolution**: Dynamic Python dispatch (e.g., reflection, callbacks passed via dicts) is not resolved statically; heuristic unique-name call edges are explicitly tagged with lower confidence (`0.65`).
- **Evaluation scale**: Current gold query set benchmarks the 9-file fixture repository; larger multi-module repositories should be benchmarked before tuning chunk sizes or embedding models.
