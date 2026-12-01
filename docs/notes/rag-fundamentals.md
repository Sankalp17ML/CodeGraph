# CodeGraph Learning Notes — RAG & Code Intelligence Fundamentals

Concise reference notes for the core concepts implemented in CodeGraph.

## 1. Tokenization & Chunking
- **Problem**: Whole files often exceed LLM context windows and blur unrelated functions together; arbitrary fixed-character splits cut functions in half.
- **Solution**: CodeGraph parses Python AST boundaries (`function`, `method`, `class`, `module`) and Markdown headings (`documentation`), falling back to bounded line windows only for unparsed/other files. Every chunk retains `file_path`, `symbol_name`, `line_start`, `line_end`, and `revision_id`.

## 2. Embeddings & Cosine Similarity
- Dense embedding models map code/text into an $n$-dimensional vector $\mathbf{v} \in \mathbb{R}^d$ (here $d = 384$).
- When vectors are **L2-normalized** ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$), cosine similarity equals the dot product:
  $$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|} = \sum_{i=1}^{d} u_i v_i$$
- FAISS `IndexFlatIP` computes this exact inner product. High cosine similarity indicates semantic relatedness, **not** execution equivalence or correctness.

## 3. Lexical Search (BM25)
- BM25 scores exact term matches while saturating repeated terms and normalizing for document length:
  $$\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D)\cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- In code, splitting `snake_case` and `camelCase` identifiers ensures queries like `"password hash"` still match `hash_password`.

## 4. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
- Vector similarity scores ($\in [-1, 1]$) and BM25 scores ($\in [0, \infty)$) are not on the same scale.
- **RRF** combines **rank positions** instead of raw scores:
  $$\text{RRF}(d) = \frac{\alpha}{k_{\text{rrf}} + \text{rank}_{\text{vec}}(d)} + \frac{1 - \alpha}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)}$$
  with $k_{\text{rrf}} = 60$. A chunk ranked #1 by both systems scores $\frac{0.5}{61} + \frac{0.5}{61} \approx 0.01639$.

## 5. Code Graph & Bounded Expansion
- Retrieval alone may find `login()` without showing `authenticate()` or `create_token()` that it calls.
- CodeGraph builds a directed NetworkX graph (`CONTAINS`, `IMPORTS`, `CALLS`, `INHERITS`, `TESTS`) and expands top retrieved seeds via **bounded BFS** (`max_hops`, `max_nodes`) prioritized by edge confidence.

## 6. Grounded Generation & Evaluation
- **Retrieval ceiling**: If the right chunk is never retrieved, the LLM cannot cite it reliably.
- Evaluate retrieval independently (`Recall@k`, `MRR`, `nDCG@k`, latency) before judging LLM phrasing, and verify every `[citation: chunk_id]` against the retrieved context and active `revision_id`.
