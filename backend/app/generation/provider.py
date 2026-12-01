"""LLM provider interface and factory for CodeGraph RAG."""

import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    temperature: float = 0.1
    max_tokens: int = 2048
    top_p: float = 0.95


class LLMProvider(Protocol):
    """Protocol for LLM providers."""

    @property
    def model_name(self) -> str:
        """Return model identifier."""
        ...

    async def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> str:
        """Generate text from prompt."""
        ...

    def generate_stream(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate text as a stream."""
        ...


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model identifier."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> str:
        """Generate text from prompt."""

    async def generate_stream(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate text as a stream (default: yield full response)."""
        result = await self.generate(prompt, config)
        yield result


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
                "the",
                "and",
                "for",
                "with",
                "what",
                "where",
                "how",
                "does",
                "this",
                "that",
                "which",
                "from",
                "into",
                "about",
                "code",
                "codebase",
            }
        }

        if not chunks:
            return (
                "I don't have enough information in the retrieved repository context "
                "to answer this."
            )

        # Check lexical overlap so unrelated questions abstain honestly in mock mode
        scored_chunks: list[tuple[int, dict[str, str]]] = []
        for ch in chunks:
            haystack = f"{ch['file']} {ch['symbol']} {ch['content']}".lower()
            overlap = sum(1 for tok in q_tokens if tok in haystack)
            scored_chunks.append((overlap, ch))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        if q_tokens and scored_chunks[0][0] == 0:
            return (
                "I don't have enough information in the retrieved repository context "
                "to answer this question reliably."
            )

        top = [ch for _, ch in scored_chunks[:3]]
        bullets = []
        for ch in top:
            first_line = next(
                (ln.strip() for ln in ch["content"].splitlines() if ln.strip()), ""
            )
            bullets.append(
                f"- `{ch['symbol']}` in `{ch['file']}` (lines {ch['lines']}): "
                f"`{first_line[:90]}` [citation: {ch['id']}]"
            )

        return (
            "Based on the retrieved repository evidence (running offline mock synthesizer):\n\n"
            + "\n".join(bullets)
        )


def create_llm_provider(
    provider_type: str = "mock",
    **kwargs: Any,
) -> BaseLLMProvider:
    """Factory to create LLM providers."""
    normalized = provider_type.lower()
    if normalized == "mock":
        return MockLLMProvider(**kwargs)
    if normalized in ("openai", "openai_compatible", "ollama"):
        from .openai_provider import OpenAICompatibleProvider

        return OpenAICompatibleProvider(**kwargs)
    raise ValueError(f"Unknown LLM provider: {provider_type}")
