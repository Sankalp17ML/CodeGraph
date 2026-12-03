# CodeGraph

CodeGraph is a **CPU-first codebase intelligence platform** combining hybrid retrieval (FAISS dense vectors + code-aware BM25), a static AST code knowledge graph, and grounded LLM answers with verifiable line-level source citations.

## Key Features

- **3-Pane Dependency Explorer UI** (`frontend/`):
  - **Left Explorer**: Collapsible directory tree with language badges and file/chunk/relation counters.
  - **Center Workspace**: Switch seamlessly between an interactive **Knowledge Graph** (3D WebGL via `3d-force-graph` with automatic 2D Canvas fallback, file labels, hop depth `1–3`, and edge filters) and **Ask AI**.
  - **Right File Details**: Syntax-clean source preview with citation line highlighting (`Preview`) and clickable `Outbound` / `Inbound` dependency lists (`Dependencies`).
- **Hybrid Retrieval + Bounded Graph Expansion** (`backend/retrieval.py`, `backend/graph.py`):
  - Combines normalized CPU embeddings (`sentence-transformers` + `FAISS`) and `camelCase`/`snake_case`-tokenized `BM25Okapi` via Reciprocal Rank Fusion (`rrf`) or weighted linear fusion.
  - Expands top seeds up to `2` hops across `CONTAINS`, `IMPORTS`, `INHERITS`, `CALLS`, and `TESTS` edges with confidence scores and hop-distance decay.
- **Grounded Answers & Verifiable Citations** (`backend/generator.py`):
  - Supports **NVIDIA NIM** (`nvidia_nim`), any **OpenAI-compatible** endpoint (`openai_compatible`, e.g., Ollama / LM Studio / OpenAI), or offline **Mock** mode (`mock`).
  - Verifies every `[citation: chunk_id]` against retrieved chunks and the active repository revision, stripping unverified citations and abstaining when evidence is insufficient.
- **Persistent Chat History & Read Aloud** (`backend/database.py`, `frontend/src/components/Chat.tsx`):
  - Stores Q&A turns, citations, and evidence per repository in SQLite (`chat_turns`).
  - Includes **Read Aloud** and **Auto-read** using browser `speechSynthesis` or local CPU **Kyutai Pocket TTS** (`pocket-tts`) with support for uploading `.mp3`/`.wav` voice samples.
- **Safe Static Ingestion** (`backend/ingestion.py`, `backend/parser.py`):
  - Parses Python via `ast.parse` without ever executing indexed repository code.
  - Enforces path traversal, symlink, file count, depth, and uncompressed size guards on uploaded `.zip` archives.

---

## Project Structure

```text
CodeGraph/
├── backend/
│   ├── main.py              # FastAPI application and HTTP endpoints
│   ├── config.py            # Typed Pydantic Settings and structured logging
│   ├── ingestion.py         # File discovery, ignore filters, inventory, safe ZIP extraction
│   ├── parser.py            # Static Python AST parser
│   ├── chunker.py           # Code-aware module/class/function/doc/fallback chunking
│   ├── embeddings.py        # CPU SentenceTransformer & deterministic Hash fallback
│   ├── vector_store.py      # FAISS index with dimension/model metadata checks
│   ├── graph.py             # NetworkX knowledge graph & bounded multi-hop expansion
│   ├── retrieval.py         # BM25 + FAISS hybrid retriever, reranker & metrics
│   ├── generator.py         # Grounded LLM providers, citations & local Pocket TTS
│   ├── database.py          # SQLite metadata, chunks & chat history storage
│   └── schemas.py           # Pydantic request and response models
├── frontend/
│   ├── public/
│   │   └── symbol.png
│   ├── src/
│   │   ├── App.tsx          # 3-pane explorer shell, search & repo modal
│   │   ├── api.ts           # Typed API client
│   │   ├── components/
│   │   │   ├── Chat.tsx            # Grounded Ask AI thread, history & Read Aloud
│   │   │   ├── CodeViewer.tsx      # Line-highlighted source preview & dependencies
│   │   │   └── KnowledgeGraph.tsx  # 3D WebGL & 2D Canvas dependency graph
│   │   ├── App.test.tsx
│   │   ├── main.tsx
│   │   └── styles.css
│   └── package.json
├── tests/
│   ├── test_ingestion.py
│   ├── test_parser.py
│   ├── test_retrieval.py
│   └── test_graph.py
├── data/
│   ├── repositories/        # Extracted ZIP uploads (gitignored)
│   └── indexes/             # Saved FAISS indexes & graphs (gitignored)
├── docs/
│   └── architecture.md
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── AGENTS.md
```

---

## Quick Start (CPU-First)

### 1. Configure Environment
```bash
cp .env.example .env
```
Key settings in `.env`:
- `CODEGRAPH_EMBEDDING_PROVIDER=sentence_transformer` (`CODEGRAPH_EMBEDDING_DEVICE=cpu`)
- `CODEGRAPH_LLM_PROVIDER=mock` (safe offline default), or set `nvidia_nim` / `openai_compatible` with `CODEGRAPH_LLM_BASE_URL`, `CODEGRAPH_LLM_MODEL`, and your `CODEGRAPH_LLM_API_KEY` (keep `.env` untracked—never commit API keys).

### 2. Install & Run Backend (Isolated `.venv`)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./.venv/bin/uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

*(Optional for custom `.mp3`/`.wav` voice cloning in Pocket TTS: built-in voices such as `alba` and `marius` work immediately; to unlock custom voice cloning weights, accept the model terms at `https://huggingface.co/kyutai/pocket-tts` and run `.venv/bin/hf auth login` once.)*

### 3. Install & Run Frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`.

---

## Running Tests & Checks

```bash
# Backend lint, type check & tests (cache-free in repo root)
.venv/bin/ruff check --no-cache --select E,F,W --ignore E402,E501 backend tests
.venv/bin/mypy --cache-dir=/dev/null --ignore-missing-imports backend
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=backend .venv/bin/python -m pytest -o cache_dir=/tmp/pytest_cache tests -v

# Frontend tests & production build
cd frontend
npm test
npm run build
```

See [docs/architecture.md](docs/architecture.md) for detailed pipeline architecture.
