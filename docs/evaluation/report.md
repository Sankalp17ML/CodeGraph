# CodeGraph Evaluation Report

Measured run of `scripts/run_eval.py` against the fixture repository `backend/data/fixtures/sample_repo`.

## Environment & Configuration

- **Date (UTC)**: `2026-12-01T07:33:49Z`
- **Platform**: `Linux-7.2.15-76070215-generic-x86_64-with-glibc2.39`
- **Python**: `3.12.3`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized, CPU)
- **Dataset**: `docs/evaluation/gold_queries.json` (7 answerable queries + 1 out-of-scope abstention query)
- **Fixture Chunks**: `40` code-aware and documentation chunks
- **Cutoff**: `k = 5`

## Retrieval Comparison (`k = 5`)

| Mode | Fusion | Recall@5 | Precision@5 | MRR | nDCG@5 | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| `vector` | `-` | `0.9524` | `0.2857` | `0.9286` | `0.9078` | `10.41` |
| `bm25` | `-` | `0.8810` | `0.3048` | `0.9048` | `0.9362` | `0.17` |
| `hybrid` | `linear` | `0.8095` | `0.2571` | `1.0000` | `0.9461` | `9.79` |
| `hybrid` | `rrf` | `0.8810` | `0.2857` | `1.0000` | `0.9712` | `9.92` |

### Interpretation

- **Why RRF beats linear score fusion**: Vector cosine similarities and BM25 unbounded scores live on incompatible scales. Min-max linear fusion dropped `Recall@5` to `0.8095` because a single high outlier distorts normalization, whereas **Reciprocal Rank Fusion (RRF)** combines rank positions directly and achieved the highest **MRR (`1.0000`)** and **nDCG@5 (`0.9712`)**.
- **Complementary strengths**: Semantic vector search achieved top `Recall@5` (`0.9524`) on natural-language phrasing, while BM25 achieved sub-millisecond lexical matching (`0.17 ms`) and stronger top-position ordering (`nDCG@5 = 0.9362`). Hybrid RRF fuses both with under `10 ms` average latency on CPU.

## Answer & Grounding Checks (Deterministic Offline `MockLLMProvider`)

- **Total queries**: `8` (7 answerable, 1 out-of-scope Kubernetes query)
- **Abstention accuracy**: `1.0000` (`8/8`)
- **Citation correctness**: `1.0000` (`21/21` citations resolved to valid retrieved chunks and exact revision)

> Note: Answer checks with `MockLLMProvider` verify context assembly, abstention gating, and citation verification deterministically without network access. When connected to an external or local LLM via `CODEGRAPH_LLM_PROVIDER=openai_compatible`, human or LLM-judge faithfulness evaluation should be re-run against the target model.

## Reproduce

```bash
PYTHONPATH=backend python3 scripts/run_eval.py
```
