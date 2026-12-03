"""Grounded LLM integration, token-budgeted context assembly, and citation verification."""

import io
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Protocol

import httpx

from config import get_settings
from database import Storage
from embeddings import EmbeddingProvider
from graph import CodeGraph, build_code_graph_from_storage
from retrieval import (
    FusionMethod,
    HybridRetriever,
    RetrievalMode,
    RetrievalOrchestrator,
    create_hybrid_retriever,
)

SYSTEM_PROMPT = """You are CodeGraph, an evidence-grounded codebase analyst.
Answer questions about the repository using ONLY the retrieved context chunks below.

RULES:
1. Distinguish confirmed facts in source code from any inferences.
2. Every factual claim MUST cite the exact chunk ID: [citation: CHUNK_ID].
3. If the context does not contain enough evidence, explicitly say:
   "I don't have enough information in the retrieved repository context to answer this."
4. Never fabricate file paths, symbol names, line numbers, or call/import edges.
5. Be concise, structured, and technically precise."""

USER_PROMPT_TEMPLATE = Template(
    """Repository Revision: $revision_id
Question: $question

Retrieved Context Chunks:
$context

Answer the question using only the context above and cite supporting chunk IDs."""
)

CHUNK_TEMPLATE = Template(
    """--- CHUNK $chunk_id ---
File: $file_path
Symbol: $symbol_name ($symbol_type)
Lines: $line_start-$line_end
Reason: $source_reason
Content:
$content
--- END CHUNK ---
"""
)

CITATION_PATTERN = re.compile(r"\[citation:\s*([^\]]+)\]")
_ABSTENTION_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "insufficient evidence",
    "not enough evidence",
)


@dataclass
class GenerationConfig:
    temperature: float = 0.1
    max_tokens: int = 2048
    top_p: float = 0.95


class LLMProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    async def generate(self, prompt: str, config: GenerationConfig | None = None) -> str: ...

    def generate_stream(
        self, prompt: str, config: GenerationConfig | None = None
    ) -> AsyncGenerator[str, None]: ...


class BaseLLMProvider(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    async def generate(self, prompt: str, config: GenerationConfig | None = None) -> str: ...

    async def generate_stream(
        self, prompt: str, config: GenerationConfig | None = None
    ) -> AsyncGenerator[str, None]:
        yield await self.generate(prompt, config)


class MockLLMProvider(BaseLLMProvider):
    """Deterministic evidence-grounded mock provider for offline use and testing."""

    _CHUNK_BLOCK_RE = re.compile(
        r"--- CHUNK (?P<id>[^\s]+) ---\n"
        r"File: (?P<file>[^\n]+)\n"
        r"Symbol: (?P<symbol>[^\n]+)\n"
        r"Lines: (?P<lines>[^\n]+)\n"
        r"(?:Reason: (?P<reason>[^\n]+)\n)?"
        r"Content:\n(?P<content>.*?)\n--- END CHUNK ---",
        re.DOTALL,
    )
    _QUESTION_RE = re.compile(r"Question:\s*(.+?)\n", re.DOTALL)

    def __init__(self, model_name: str = "mock-grounded"):
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,  # noqa: ARG002
    ) -> str:
        chunks = [m.groupdict() for m in self._CHUNK_BLOCK_RE.finditer(prompt)]
        q_match = self._QUESTION_RE.search(prompt)
        question = q_match.group(1).strip() if q_match else ""
        q_tokens = {
            tok
            for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", question.lower())
            if len(tok) > 2
            and tok
            not in {
                "the", "and", "for", "with", "what", "where", "how", "does",
                "this", "that", "which", "from", "into", "about", "code", "codebase",
            }
        }
        if not chunks:
            return (
                "I don't have enough information in the retrieved repository context "
                "to answer this."
            )

        scored = [
            (
                sum(
                    1
                    for tok in q_tokens
                    if tok in f"{ch['file']} {ch['symbol']} {ch['content']}".lower()
                ),
                ch,
            )
            for ch in chunks
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        if q_tokens and scored[0][0] == 0:
            return (
                "I don't have enough information in the retrieved repository context "
                "to answer this question reliably."
            )

        bullets = []
        for _, ch in scored[:3]:
            first_line = next((ln.strip() for ln in ch["content"].splitlines() if ln.strip()), "")
            bullets.append(
                f"- `{ch['symbol']}` in `{ch['file']}` (lines {ch['lines']}): "
                f"`{first_line[:90]}` [citation: {ch['id']}]"
            )
        return (
            "Based on the retrieved repository evidence (running offline mock synthesizer):\n\n"
            + "\n".join(bullets)
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Provider calling any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        model_name: str = "qwen2.5-coder:7b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "",
        timeout_seconds: float = 60.0,
    ):
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        cfg = config or GenerationConfig()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "top_p": cfg.top_p,
        }
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions", json=payload, headers=headers
            )
            if response.status_code >= 400:
                raise RuntimeError(
                    f"LLM endpoint returned HTTP {response.status_code}: {response.text[:300]}"
                )
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM endpoint returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None and isinstance(message.get("reasoning_content"), str):
            content = message.get("reasoning_content")
        if not isinstance(content, str):
            raise RuntimeError("LLM endpoint response missing string message content")
        return content


def create_llm_provider(provider_type: str = "mock", **kwargs: Any) -> BaseLLMProvider:
    normalized = provider_type.lower()
    if normalized == "mock":
        return MockLLMProvider(**kwargs)
    if normalized in ("openai", "openai_compatible", "ollama", "nvidia", "nvidia_nim", "nim"):
        if normalized in ("nvidia", "nvidia_nim", "nim"):
            kwargs.setdefault("base_url", "https://integrate.api.nvidia.com/v1")
        return OpenAICompatibleProvider(**kwargs)
    raise ValueError(f"Unknown LLM provider: {provider_type}")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def assemble_context(
    chunks: list[dict[str, Any]], max_context_tokens: int = 3500
) -> tuple[str, list[dict[str, Any]]]:
    parts: list[str] = []
    included: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    used_tokens = 0

    for i, chunk in enumerate(chunks):
        chunk_id = str(chunk.get("chunk_id") or f"chunk_{i}")
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        rendered = CHUNK_TEMPLATE.substitute(
            chunk_id=chunk_id,
            file_path=chunk.get("file_path", "unknown"),
            symbol_name=chunk.get("symbol_name") or "unknown",
            symbol_type=chunk.get("symbol_type") or chunk.get("chunk_type") or "unknown",
            line_start=chunk.get("line_start", 0),
            line_end=chunk.get("line_end", 0),
            source_reason=chunk.get("source_reason") or "retrieved",
            content=chunk.get("content", ""),
        )
        cost = estimate_tokens(rendered)
        if included and (used_tokens + cost) > max_context_tokens:
            break
        parts.append(rendered)
        included.append(chunk)
        used_tokens += cost
    return "\n".join(parts), included


def build_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    revision_id: str = "unknown",
    max_context_tokens: int = 3500,
) -> tuple[str, str, list[dict[str, Any]]]:
    context, included = assemble_context(chunks, max_context_tokens=max_context_tokens)
    user_prompt = USER_PROMPT_TEMPLATE.substitute(
        revision_id=revision_id, question=question, context=context
    )
    return SYSTEM_PROMPT, user_prompt, included


@dataclass
class Citation:
    chunk_id: str
    file_path: str
    symbol_name: str | None
    line_start: int
    line_end: int
    revision_id: str
    text_span: tuple[int, int]


def extract_citations(answer: str) -> list[Citation]:
    return [
        Citation(
            chunk_id=m.group(1).strip(),
            file_path="",
            symbol_name=None,
            line_start=0,
            line_end=0,
            revision_id="",
            text_span=(m.start(), m.end()),
        )
        for m in CITATION_PATTERN.finditer(answer)
    ]


def verify_citations(
    answer: str,
    citations: list[Citation],
    chunks: list[dict[str, Any]],
    expected_revision_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    chunk_map = {str(c["chunk_id"]): c for c in chunks}
    verified: list[dict[str, Any]] = []
    invalid_ids: set[str] = set()

    for citation in citations:
        chunk = chunk_map.get(citation.chunk_id)
        chunk_rev = str(chunk.get("revision_id", "")) if chunk else ""
        revision_ok = expected_revision_id is None or not chunk_rev or chunk_rev == expected_revision_id
        if chunk and revision_ok:
            verified.append(
                {
                    "chunk_id": citation.chunk_id,
                    "file_path": chunk.get("file_path", ""),
                    "symbol_name": chunk.get("symbol_name"),
                    "symbol_type": chunk.get("symbol_type"),
                    "line_start": int(chunk.get("line_start", 0)),
                    "line_end": int(chunk.get("line_end", 0)),
                    "revision_id": chunk_rev or (expected_revision_id or ""),
                    "text_span": citation.text_span,
                    "valid": True,
                }
            )
        else:
            invalid_ids.add(citation.chunk_id)
            verified.append(
                {
                    "chunk_id": citation.chunk_id,
                    "file_path": "INVALID",
                    "symbol_name": None,
                    "line_start": 0,
                    "line_end": 0,
                    "revision_id": chunk_rev,
                    "error": "Citation does not match retrieved evidence or revision",
                    "text_span": citation.text_span,
                    "valid": False,
                }
            )

    cleaned_answer = answer
    if invalid_ids:
        cleaned_answer = CITATION_PATTERN.sub(
            lambda m: (
                "[unverified-citation-removed]" if m.group(1).strip() in invalid_ids else m.group(0)
            ),
            answer,
        )
    return cleaned_answer, verified


def format_citations_for_ui(verified: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c["chunk_id"],
            "file_path": c["file_path"],
            "symbol": c.get("symbol_name"),
            "lines": f"{c.get('line_start', 0)}-{c.get('line_end', 0)}",
            "line_start": int(c.get("line_start", 0)),
            "line_end": int(c.get("line_end", 0)),
            "revision_id": c.get("revision_id", ""),
            "valid": bool(c.get("valid", c.get("file_path") != "INVALID")),
        }
        for c in verified
    ]


@dataclass
class RAGResponse:
    answer: str
    citations: list[dict[str, Any]]
    chunks_used: list[dict[str, Any]]
    query: str
    repository_id: str
    revision_id: str = ""
    abstained: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """RAG pipeline: retrieve -> rerank & expand graph -> assemble context -> generate -> verify."""

    def __init__(
        self,
        repository_id: str,
        storage: Storage,
        index_path: str | Path,
        retriever: HybridRetriever | None = None,
        graph: CodeGraph | None = None,
        orchestrator: RetrievalOrchestrator | None = None,
        llm_provider: BaseLLMProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        revision_id: str | None = None,
    ):
        self.repository_id = repository_id
        self.storage = storage
        repo = storage.get_repository(repository_id)
        self.revision_id = revision_id or (str(repo["revision"]) if repo else "")

        if retriever is not None:
            self.retriever = retriever
        else:
            if embedding_provider is None:
                raise ValueError("embedding_provider required if retriever not provided")
            self.retriever = create_hybrid_retriever(
                repository_id, storage, Path(index_path), embedding_provider
            )

        if graph is not None:
            self.graph = graph
        else:
            graph_file = Path(index_path).with_suffix(".graph.json")
            self.graph = (
                CodeGraph.load(graph_file)
                if graph_file.exists()
                else build_code_graph_from_storage(storage, repository_id)
            )

        self.orchestrator = orchestrator or RetrievalOrchestrator(self.retriever, self.graph)
        self.llm = llm_provider or create_llm_provider("mock")

    async def query(
        self,
        question: str,
        k: int = 10,
        alpha: float = 0.5,
        mode: RetrievalMode = "hybrid",
        fusion: FusionMethod = "rrf",
        expand_graph: bool = True,
        rerank: bool = True,
        max_context_tokens: int | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> RAGResponse:
        settings = get_settings()
        budget = max_context_tokens or settings.max_context_tokens

        retrieval_output = self.orchestrator.retrieve(
            query=question,
            k=k,
            alpha=alpha,
            mode=mode,
            fusion=fusion,
            rerank=rerank,
            expand_graph=expand_graph,
            graph_max_hops=settings.graph_max_hops,
            graph_max_nodes=settings.graph_max_expansion_nodes,
        )
        if not retrieval_output.items:
            return RAGResponse(
                answer=(
                    "I don't have enough information in the retrieved repository context "
                    "to answer this question."
                ),
                citations=[],
                chunks_used=[],
                query=question,
                repository_id=self.repository_id,
                revision_id=self.revision_id,
                abstained=True,
                diagnostics=retrieval_output.diagnostics.to_dict(),
            )

        raw_chunks = [item.to_dict() for item in retrieval_output.items]
        system_prompt, user_prompt, included_chunks = build_prompt(
            question, raw_chunks, self.revision_id or "unknown", budget
        )
        answer = await self.llm.generate(f"{system_prompt}\n\n{user_prompt}", generation_config)

        extracted = extract_citations(answer)
        verified_answer, verified_citations = verify_citations(
            answer, extracted, included_chunks, expected_revision_id=self.revision_id or None
        )
        formatted = format_citations_for_ui(verified_citations)
        abstained = any(phrase in verified_answer.lower() for phrase in _ABSTENTION_PHRASES)

        return RAGResponse(
            answer=verified_answer,
            citations=formatted,
            chunks_used=included_chunks,
            query=question,
            repository_id=self.repository_id,
            revision_id=self.revision_id,
            abstained=abstained,
            diagnostics={
                **retrieval_output.diagnostics.to_dict(),
                "llm_provider": self.llm.model_name,
                "context_chunks": len(included_chunks),
            },
        )


def create_rag_pipeline(
    repository_id: str,
    storage: Storage,
    index_path: str | Path,
    embedding_provider: EmbeddingProvider,
    llm_provider_type: str | None = None,
    **llm_kwargs: Any,
) -> RAGPipeline:
    settings = get_settings()
    provider_type = llm_provider_type or settings.llm_provider
    normalized = provider_type.lower()
    remote_types = ("openai", "openai_compatible", "ollama", "nvidia", "nvidia_nim", "nim")
    if normalized in remote_types and not llm_kwargs:
        base_url = settings.llm_base_url
        if normalized in ("nvidia", "nvidia_nim", "nim") and "localhost:11434" in base_url:
            base_url = "https://integrate.api.nvidia.com/v1"
        llm_kwargs = {
            "model_name": settings.llm_model,
            "base_url": base_url,
            "api_key": settings.llm_api_key,
            "timeout_seconds": settings.llm_timeout_seconds,
        }
    return RAGPipeline(
        repository_id=repository_id,
        storage=storage,
        index_path=index_path,
        embedding_provider=embedding_provider,
        llm_provider=create_llm_provider(provider_type, **llm_kwargs),
    )


CATALOG_VOICES: tuple[str, ...] = (
    "alba",
    "cosette",
    "marius",
    "javert",
    "jean",
    "anna",
    "vera",
    "fantine",
    "charles",
    "paul",
    "eponine",
    "azelma",
    "george",
    "mary",
    "jane",
    "michael",
    "eve",
)


class VoiceCloningUnavailableError(ValueError):
    """Raised when a custom voice prompt requires gated Pocket TTS voice-cloning weights."""


def clean_text_for_speech(text: str) -> str:
    """Strip citations and markdown syntax so spoken answers sound natural."""
    cleaned = re.sub(r"\[citation:\s*[^\]]+\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"```[a-z]*\n?([\s\S]*?)```", " code snippet omitted. ", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[*_`]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def decode_audio_to_wav(raw_bytes: bytes, max_seconds: float = 30.0) -> bytes:
    """Decode an uploaded audio file (.mp3/.wav/.ogg/.flac/.m4a) into 24kHz mono WAV bytes."""
    import av  # type: ignore[import-not-found]
    import numpy as np
    from scipy.io import wavfile  # type: ignore[import-untyped]

    resampler = av.AudioResampler(format="flt", layout="mono", rate=24000)
    chunks: list[Any] = []
    max_samples = int(max_seconds * 24000)
    collected = 0

    open_ctx: Any = av.open(io.BytesIO(raw_bytes))
    with open_ctx as container:
        if not container.streams.audio:
            raise ValueError("Uploaded file contains no audio stream")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1)
                chunks.append(arr)
                collected += len(arr)
                if collected >= max_samples:
                    break
            if collected >= max_samples:
                break

    if collected < max_samples:
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Could not decode any audio frames from file")

    mono = np.concatenate(chunks)[:max_samples].astype(np.float32)
    if len(mono) < 2400:
        raise ValueError("Voice sample is too short; provide at least 0.5 seconds of audio")

    peak = float(np.max(np.abs(mono)))
    if peak > 1.0:
        mono = mono / peak

    out = io.BytesIO()
    wavfile.write(out, 24000, mono)
    return out.getvalue()


class VoiceSynthesizer:
    """CPU-first local TTS & zero-shot voice cloning wrapper around Kyutai Pocket TTS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._state_cache: dict[str, Any] = {}

    def is_available(self) -> bool:
        try:
            import pocket_tts  # type: ignore[import-not-found] # noqa: F401
            return True
        except ImportError:
            return False

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from pocket_tts import TTSModel  # type: ignore[import-not-found]

                    model = TTSModel.load_model()
                    model.cpu()
                    self._model = model
        return self._model

    def has_custom_weights(self) -> bool:
        try:
            model = self._get_model()
            return bool(getattr(model, "has_custom_weights", False))
        except Exception:
            return False

    def invalidate_custom_cache(self) -> None:
        self._state_cache.pop("custom", None)

    def _get_voice_state(
        self, voice: str, custom_wav_path: Path | None = None
    ) -> dict[str, Any]:
        model = self._get_model()
        if voice == "custom":
            if custom_wav_path is None or not custom_wav_path.exists():
                raise FileNotFoundError("No custom voice sample uploaded")
            if "custom" not in self._state_cache:
                try:
                    self._state_cache["custom"] = model.get_state_for_audio_prompt(
                        custom_wav_path, truncate=True
                    )
                except ValueError as exc:
                    msg = str(exc)
                    if "voice cloning" in msg.lower() or "auth login" in msg.lower():
                        raise VoiceCloningUnavailableError(
                            "Custom voice cloning weights require accepting the terms at "
                            "https://huggingface.co/kyutai/pocket-tts and running "
                            "`.venv/bin/hf auth login`. You can use any built-in catalog voice "
                            "immediately in the meantime."
                        ) from exc
                    raise
            return self._state_cache["custom"]  # type: ignore[no-any-return]

        chosen = voice if voice in CATALOG_VOICES else "alba"
        if chosen not in self._state_cache:
            self._state_cache[chosen] = model.get_state_for_audio_prompt(chosen)
        return self._state_cache[chosen]  # type: ignore[no-any-return]

    def synthesize_wav(
        self, text: str, voice: str = "alba", custom_wav_path: Path | None = None
    ) -> bytes:
        import numpy as np
        from scipy.io import wavfile  # type: ignore[import-untyped]

        spoken = clean_text_for_speech(text)
        if not spoken:
            raise ValueError("Nothing readable to speak")

        model = self._get_model()
        state = self._get_voice_state(voice, custom_wav_path=custom_wav_path)

        # Split long answers into sentence chunks so Pocket TTS keeps natural pacing on CPU
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", spoken[:2500])
            if s.strip()
        ] or [spoken[:600]]

        parts: list[Any] = []
        with self._lock:
            for sent in sentences[:12]:
                audio_tensor = model.generate_audio(state, sent)
                parts.append(audio_tensor.detach().cpu().numpy().reshape(-1))

        combined = np.concatenate(parts).astype(np.float32)
        out = io.BytesIO()
        wavfile.write(out, int(getattr(model, "sample_rate", 24000)), combined)
        return out.getvalue()
