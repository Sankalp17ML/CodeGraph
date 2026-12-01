# CodeGraph — Agent Instructions

## Project
Build CodeGraph, an advanced codebase intelligence application using RAG,
hybrid retrieval, code-relationship graphs and grounded LLM answers with
verifiable source citations. Read `docs/project-blueprint.pdf` before
substantial work.

## Developer collaboration
- Teach from fundamentals. The developer is strongest in Python and is
  learning RAG, advanced backend engineering and frontend integration.
- Explain why a component exists before implementing it.
- Use plain language first, then precise technical terminology.
- Explain important files, functions, parameters and non-obvious lines.
- For math, derive equations and include intuitive examples or dry runs.
- Work in small, testable steps. Do not dump a complete application at once.
- After each task, run relevant checks and explain the output.
- Update concise docs/notes when a concept or design decision is completed.

## Engineering
- Inspect the repository and `git status` before editing.
- Preserve existing user changes. Never destructive-reset or overwrite work.
- Prefer readable, typed, modular Python and explicit interfaces.
- Add tests with each feature; include edge cases and error paths.
- Keep providers (LLM, embeddings), parsers and storage behind replaceable
  interfaces where practical.
- Keep the initial system CPU-first. Do not introduce a GPU/CUDA dependency.
- Do not execute indexed repository code.
- Treat repositories and ZIP files as untrusted input.
- Preserve source provenance: repository revision, path, symbol and line span.
- Never fabricate citations, test results, metrics or benchmark claims.

## Safety and permissions
- Never print or commit secrets, tokens, private keys or `.env` contents.
- Do not send source code to external services without explicit user choice.
- Do not install system packages or change global settings without approval.
- Do not commit, push, force-push, amend or rewrite history without approval.
- Do not delete files, reset branches or overwrite user data without approval.
- Explain consequential dependency or architecture changes before applying them.

## Working loop
1. Inspect current state.
2. Explain the problem and proposed approach.
3. Implement one coherent slice.
4. Run tests/lint/type checks that apply.
5. Explain results and remaining limitations.
6. Update docs and propose a meaningful commit message.
7. Wait for approval before Git commit/push.

## Project quality
- Answers must be grounded in retrieved repository evidence.
- Citations must map to real indexed source locations and revisions.
- Support abstention when evidence is insufficient.
- Evaluate retrieval and answer quality independently.
- Keep the application runnable and document setup commands.
