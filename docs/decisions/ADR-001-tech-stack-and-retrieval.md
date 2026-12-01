# ADR-001: CPU-First Stack, Hybrid RRF, and Replaceable Adapters

- **Status**: Accepted
- **Date**: 2026-12-01

## Context

CodeGraph targets an entry-level portfolio-grade codebase intelligence system that runs reliably on a standard Linux laptop CPU without requiring discrete GPU/CUDA dependencies or cloud vector/graph databases.

## Decisions

1. **CPU-first local embeddings (`sentence-transformers/all-MiniLM-L6-v2` on `cpu`)** behind `EmbeddingProvider`:
   - 384-dimensional normalized vectors, fast CPU inference, zero external API cost, and deterministic `HashEmbeddingProvider` available for fast unit/API tests.
2. **FAISS CPU (`IndexFlatIP`) + versioned `.meta.json`**:
   - Exact cosine similarity via inner product on L2-normalized vectors. Metadata (`model_name`, `dimension`, `revision_id`) is persisted and checked on load to prevent silent vector/model mismatches.
3. **Code-aware BM25 + Reciprocal Rank Fusion (`rrf_k=60`)**:
   - Exact symbol names (`hash_password`, `UserSession`) are split into identifier + snake/camel sub-tokens for `BM25Okapi` and fused with FAISS ranks via RRF rather than adding incompatible raw similarity scores.
4. **NetworkX directed graph with provenance & confidence**:
   - Explicitly separates parser-confirmed edges (`CONTAINS`, `IMPORTS`, `INHERITS`, confidence `1.0`) from resolved local calls (`0.90–0.95`) and unique-name heuristic calls (`0.65`), with bounded BFS expansion (`max_hops`, `max_nodes`).
5. **SQLite + JSON graph persistence**:
   - Single-file local database (`repositories`, `chunks`, `indexing_jobs`) and deterministic JSON graph snapshot; easily migratable to PostgreSQL or Neo4j if multi-user scale demands it.
6. **Provider-neutral LLM adapter (`mock` default, `openai_compatible` HTTP)**:
   - Keeps source code local unless the developer explicitly configures a local Ollama/vLLM or hosted `/v1/chat/completions` endpoint.
