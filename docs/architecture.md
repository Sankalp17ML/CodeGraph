# CodeGraph Architecture

CodeGraph is a CPU-first codebase intelligence application combining repository ingestion, AST parsing, code-aware chunking, hybrid dense + sparse retrieval, a code relationship graph, and strictly grounded LLM generation with verifiable source citations.

## Repository Layout

```text
CodeGraph/
├── backend/
│   ├── main.py          # FastAPI application and HTTP endpoints
│   ├── config.py        # Typed Pydantic Settings and structured logging
│   ├── ingestion.py     # File discovery, ignore filters, inventory, safe ZIP extraction
│   ├── parser.py        # Static Python AST parser (never executes indexed code)
│   ├── chunker.py       # Code-aware module/class/function/doc/fallback chunking
│   ├── embeddings.py    # CPU SentenceTransformer & deterministic Hash fallback
│   ├── vector_store.py  # FAISS vector index with dimension/model metadata checks
│   ├── graph.py         # NetworkX relationship graph & bounded multi-hop expansion
│   ├── retrieval.py     # BM25 + FAISS RRF/linear hybrid retriever, reranker & metrics
│   ├── generator.py     # Token-budgeted context, OpenAI-compatible/Mock LLM, citations
│   ├── database.py      # SQLite metadata & chunk provenance storage
│   └── schemas.py       # Pydantic API request/response schemas
├── frontend/
│   ├── src/
│   │   ├── App.tsx                    # Main workspace shell & sidebar
│   │   ├── api.ts                     # Typed API client & response models
│   │   ├── components/
│   │   │   ├── Chat.tsx               # Grounded Q&A, evidence cards & retrieval controls
│   │   │   ├── CodeViewer.tsx         # Source file & line-highlighted inspector
│   │   │   └── KnowledgeGraph.tsx     # 3D WebGL force graph + interactive 2D Canvas fallback
│   │   ├── App.test.tsx               # Frontend integration tests
│   │   ├── main.tsx                   # React entrypoint
│   │   └── styles.css                 # Warm white/yellow/orange theme
│   └── package.json
├── tests/
│   ├── test_ingestion.py
│   ├── test_parser.py
│   ├── test_retrieval.py
│   └── test_graph.py
├── data/
│   ├── repositories/    # Extracted ZIP uploads
│   └── indexes/         # Saved FAISS indexes (.faiss, .pkl, .meta.json) & graphs
└── docs/
    └── architecture.md
```

## End-to-End Pipelines

### 1. Indexing Pipeline
1. **Ingestion (`ingestion.py`)**: Discovers text source files while honoring `.gitignore`, skipping binaries/large blobs, and enforcing traversal/symlink/size/count/depth guards on uploaded `.zip` archives.
2. **Parsing & Chunking (`parser.py`, `chunker.py`)**: Parses Python files safely via `ast.parse` without importing or executing repository code, then emits deterministic `module`, `class`, `function`, `method`, `documentation`, and `fallback` chunks with full `(repository_id, revision_id, file_path, symbol_name, line_start, line_end)` provenance.
3. **Embeddings & Storage (`embeddings.py`, `vector_store.py`, `database.py`)**: Computes L2-normalized CPU embeddings, writes vectors to `data/indexes/<repo_id>.faiss` plus `.meta.json` (model/dimension guardrails), and persists chunks and repository metadata in `data/codegraph.db`.
4. **Knowledge Graph (`graph.py`)**: Builds a directed NetworkX graph with `CONTAINS`, `IMPORTS`, `INHERITS`, `CALLS`, and `TESTS` edges annotated with confidence scores and provenance reasons, saved to `data/indexes/<repo_id>.graph.json`.

### 2. Query & Grounded Answer Pipeline
1. **Hybrid Search (`retrieval.py`)**: Runs FAISS cosine similarity and code-tokenized `BM25Okapi` in parallel, combining scores via Reciprocal Rank Fusion (`rrf`) or linear weighted fusion, with metadata filtering (`language`, `chunk_type`, `file_path`, `is_test`).
2. **Graph Expansion & Reranking (`retrieval.py`, `graph.py`)**: Applies lexical overlap reranking and bounded BFS expansion (`max_hops`, `max_expansion_nodes`) over `CodeGraph` to surface callers, callees, and parent definitions.
3. **Context Assembly & Generation (`generator.py`)**: Packs top evidence within a token budget, prompts the configured provider (`mock` offline default or `openai_compatible` local/remote endpoint), and runs citation verification to ensure every `[citation: chunk_id]` maps to retrieved chunks at the repository's active revision—abstaining cleanly when evidence is missing.

### 3. Frontend Integration (`frontend/`)
- Vite proxies `/api/*` directly to `http://127.0.0.1:8000` (avoiding IPv6 `::1` localhost mismatches).
- `KnowledgeGraph.tsx` attempts `3d-force-graph` (WebGL) first and automatically falls back to an interactive 2D Canvas force/circular renderer + node inspector if WebGL is unavailable in the browser.
