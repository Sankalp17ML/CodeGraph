# CodeGraph Evaluation & Benchmark Results

Recorded on `2026-12-19` against the `codegraph` repository (`ddb3ed86`, `sentence-transformers/all-MiniLM-L6-v2` on CPU) and the 5 indexed repositories stored under `data/indexes/`.

Reproducible benchmark artifacts:
- Evaluation dataset (40 queries: 32 answerable, 8 out-of-scope abstention): [eval_dataset.json](file:///home/chintu/Documents/Codex/codegraph/benchmarks/eval_dataset.json)
- Benchmark runner script: [run_benchmarks.py](file:///home/chintu/Documents/Codex/codegraph/benchmarks/run_benchmarks.py)
- Raw JSON output: [results.json](file:///home/chintu/Documents/Codex/codegraph/benchmarks/results.json)

---

## 1. Retrieval Quality (40-Query Benchmark on `ddb3ed86`)

Evaluated across the 32 answerable queries in `benchmarks/eval_dataset.json` (the remaining 8 queries are out-of-scope abstention checks in Section 2).

### Retrieval Mode Comparison

| Mode / Stage | Recall@5 | Recall@10 | MRR | nDCG | Retrieval p50 (ms) | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` only (`k=5` / `k=10`) | 0.5469 | 0.6562 | 0.6026 | 0.4718 (`@5`) / 0.5205 (`@10`) | 1.50 / 1.22 | 2.93 / 1.89 |
| `vector` dense-only (`k=5` / `k=10`) | 0.6771 | 0.7865 | 0.7094 (`@5`) / 0.7133 (`@10`) | 0.6189 (`@5`) / 0.6618 (`@10`) | 15.07 / 11.76 | 42.79 / 13.40 |
| `hybrid` (RRF, `k=5` / `k=10`) | 0.6979 | 0.7760 | 0.7318 (`@5`) / 0.7370 (`@10`) | 0.6253 (`@5`) / 0.6595 (`@10`) | 14.17 / 14.07 | 17.26 / 16.41 |
| `hybrid` (RRF) + `LexicalOverlapReranker` (`k=5` / `k=10`) | 0.6719 | 0.7760 | **0.7526** (`@5` & `@10`) | 0.6117 (`@5`) / 0.6582 (`@10`) | 16.07 / 16.97 | 28.60 / 21.88 |
| `hybrid` (RRF) + Reranker + `CodeGraph` (`k=5` seeds + graph, `@10`) | — | **0.7865** | **0.7571** | 0.6614 (`@10`) | 15.70 | 19.09 |
| `hybrid` (RRF) + Reranker + `CodeGraph` (`k=10` seeds + up to 12 graph neighbors, production RAG config) | — | **0.8542** (full context) | 0.7543 | **0.6869** | 16.93 | 20.80 |

### Relative Improvements Over Baselines

- **Hybrid RRF vs baselines (`k=5`)**:
  - Recall@5 improved from **0.5469** (BM25-only) to **0.6979** (**+27.6%**) and from **0.6771** (dense-only) to **0.6979** (**+3.1%**).
  - MRR@5 improved from **0.6026** (BM25-only) to **0.7318** (**+21.4%**) and from **0.7094** (dense-only) to **0.7318** (**+3.2%**).
- **Reranking (`LexicalOverlapReranker`)**:
  - Boosted MRR from **0.7370** (hybrid RRF `@10`) to **0.7526** (**+2.1%** over hybrid RRF, **+5.5%** over dense-only `0.7133`, and **+24.9%** over BM25-only `0.6026`).
- **Graph Expansion + Reranking (`CodeGraph.expand_bounded`, `max_hops=2`, `max_nodes=12`)**:
  - At a fixed `@10` budget (`k=5` seeds + up to 5 graph neighbors), Recall@10 rose from **0.6979** (`hybrid_rrf_k5`) to **0.7865** (**+12.7%** relative) and MRR rose to **0.7571** (**+6.1%** over dense-only `@10`, **+25.6%** over BM25-only `@10`).
  - Under the production RAG context configuration (`k=10` seeds + rerank + graph expansion), Recall rose from **0.7760** (`hybrid_rrf_k10`) to **0.8542** (**+10.1%** over hybrid RRF `@10`, **+8.6%** over dense-only `@10`, **+30.2%** over BM25-only `@10`), while nDCG rose from **0.6595** to **0.6869** (**+4.2%**).

---

## 2. Answer Quality & Grounding (NVIDIA NIM `poolside/laguna-xs-2.1`)

Evaluated on a 20-query stratified subset (12 answerable queries evenly sampled across all modules + all 8 out-of-scope abstention queries) using the configured `nvidia_nim` provider (`poolside/laguna-xs-2.1`, `timeout_seconds=300.0`):

- **Citation validity rate (post-verification)**: **100.0%** (`76 / 76` citations remaining in verified answers mapped to real retrieved chunks at the active repository revision).
- **Pre-verification vs post-verification unverified citation rate**:
  - **Before verification (`verify_citations`)**: **1.30%** unverified citation rate (`1 / 77` emitted citations invalid across `1 / 11` citing responses, occurring on `q21`; pre-verification validity rate **98.70%**).
  - **After verification (`verify_citations`)**: **0.00%** unverified citation rate (`0 / 76`; the invalid `[citation: ...]` reference was replaced with `[unverified-citation-removed]`).
- **Abstention accuracy**:
  - **Out-of-scope abstention accuracy**: **100.0%** (`8 / 8` unanswerable queries correctly abstained).
  - **False abstention rate on answerable queries**: **8.33%** (`1 / 12` answerable queries abstained — `q07` about Markdown documentation chunking).
  - **Overall abstention classification accuracy**: **95.0%** (`19 / 20` queries).

---

## 3. Performance & Scale

### Query Latency

- **Retrieval-only latency (32 answerable queries, warm CPU model)**:
  - `bm25` (`k=10`): p50 **1.22 ms**, p95 **1.89 ms**
  - `vector` (`k=10`): p50 **11.76 ms**, p95 **13.40 ms**
  - `hybrid` RRF (`k=10`): p50 **14.07 ms**, p95 **16.41 ms**
  - Full orchestrator (`hybrid` RRF + rerank + graph expansion, `k=10`): p50 **16.93 ms**, p95 **20.80 ms**
- **End-to-end RAG latency with NVIDIA NIM (`poolside/laguna-xs-2.1`, 20 queries)**:
  - Retrieval phase: p50 **19.36 ms**, p95 **25.06 ms**
  - LLM generation phase: p50 **77,680.23 ms** (**77.68 s**), p95 **214,257.91 ms** (**214.26 s**)
  - End-to-end total: p50 **77,698.92 ms** (**77.70 s**), p95 **214,275.92 ms** (**214.28 s**), mean **102,406.92 ms** (**102.41 s**)
  - *Operational note*: Full 3,500-token RAG prompts to `poolside/laguna-xs-2.1` exceeded the default `CODEGRAPH_LLM_TIMEOUT_SECONDS=60.0` (single-query probe took `164.66s`), so benchmarking used `timeout_seconds=300.0`.

### Indexing Speed (CPU, `all-MiniLM-L6-v2`)

Measured in an isolated temporary directory over the live workspace copy (`38` discoverable files, `430` chunks, `423` graph nodes, `742` graph edges):
- **Total indexing time (chunking + CPU embedding + FAISS + SQLite + CodeGraph JSON)**: **38.508 s** (`38.485 s` embed/FAISS/SQLite + `0.023 s` graph build/save)
- **Throughput**: **11.17 chunks/sec** (**0.99 files/sec**)

### Scale Tested (`data/indexes/*.meta.json` & `*.graph.json`)

Across the **5 indexed repositories** (excluding transient pytest `sample-repo` fixtures):

| Repository ID | Name | Files | Chunks (DB / Meta) | Graph Nodes | Graph Edges | Index Disk Footprint |
|---|---|---:|---:|---:|---:|---:|
| `dc85fa7b` | `Cardiac-Risk (2)` | 53 | 648 / 648 | 648 | 105 | 5,131.6 KB (5.01 MB) |
| `666e680d` | `market-regime-detection` | 77 | 148 / 148 | 148 | 238 | 395.2 KB |
| `86ff27be` | `llm-lab` | 47 | 258 / 258 | 258 | 73 | 1,139.8 KB (1.11 MB) |
| `ddb3ed86` | `codegraph` | 36 | 409 / 416 | 409 | 692 | 1,432.9 KB (1.40 MB) |
| `c4a0be67` | `CodeGraph_Sample_Task_Manager` | 8 | 37 / 37 | 37 | 67 | 89.5 KB |
| **Total (5 repos)** | — | **221** | **1,500 / 1,507** | **1,500** | **1,175** | **8,189.0 KB (8.00 MB)** |

### Memory Footprint (CPU-First, `device="cpu"`)

- Baseline Python process RSS: **80.34 MiB**
- After loading `sentence-transformers/all-MiniLM-L6-v2` on CPU (cold load **9.872 s**): **918.91 MiB**
- After loading `ddb3ed86` FAISS index, BM25 corpus, SQLite chunks, and NetworkX graph: **927.60 MiB** (+8.69 MiB for repo index & graph)

---

## 4. Engineering Quality

- **Automated tests**: **25 test cases total** (**22 passed** backend `pytest` + **3 passed** frontend `vitest`)
- **Backend test coverage (`pytest --cov=backend`)**: **84%** overall (**2,351** statements, **367** missed; e.g., `schemas.py` 100%, `config.py` 97%, `parser.py` 97%, `chunker.py` 92%, `graph.py` 87%, `retrieval.py` 87%, `ingestion.py` 86%)
- **Lines of code**:
  - `backend/*.py`: **4,697** lines
  - `frontend/src/**` (`.ts`, `.tsx`, `.css`, including `App.test.tsx`): **3,566** lines
  - **Backend + Frontend total**: **8,263** lines (plus **825** lines in `tests/*.py` = **9,088** lines excluding `benchmarks/`)
- **API endpoints**: **20** `/api/v1` endpoints on `router` in `backend/main.py` (plus `/health` and `/` on `app` = **22** HTTP endpoints total)

---

## 5. Security Limits (`backend/config.py` & `backend/ingestion.py`)

Configured and enforced defaults:
- **Max ZIP upload size**: `50 MB` (`max_zip_size_mb = 50`)
- **Max ZIP expanded size**: `200 MB` (`max_zip_expanded_mb = 200`)
- **Max ZIP file count**: `5,000` files (`max_zip_files = 5000`)
- **Max ZIP directory nesting depth**: `12` (`max_zip_depth = 12`)
- **Max inspectable individual file size**: `10 MB` (`max_file_size_bytes = 10485760`)
- **Additional guards**: Rejects symlinks (`S_ISLNK`), absolute/drive paths, `..` traversal, and local paths under system prefixes (`/etc`, `/proc`, `/sys`, `/dev`, `/root`, `/boot`) or outside `CODEGRAPH_PERMITTED_ROOTS`.
