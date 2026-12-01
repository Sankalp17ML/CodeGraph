"""Tests for M8: grounded prompts, context budgeting, citation verification, and LLM adapters."""

import httpx
import pytest

from app.generation import (
    GenerationConfig,
    MockLLMProvider,
    OpenAICompatibleProvider,
    assemble_context,
    extract_citations,
    verify_citations,
)


def test_assemble_context_deduplicates_and_respects_token_budget() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "file_path": "auth/handlers.py",
            "symbol_name": "login",
            "symbol_type": "function",
            "line_start": 59,
            "line_end": 64,
            "content": "def login():\n    return create_token(user)\n" + ("x" * 200),
        },
        {
            "chunk_id": "c1",  # duplicate
            "file_path": "auth/handlers.py",
            "symbol_name": "login",
            "line_start": 59,
            "line_end": 64,
            "content": "duplicate",
        },
        {
            "chunk_id": "c2",
            "file_path": "auth/models.py",
            "symbol_name": "User",
            "line_start": 10,
            "line_end": 25,
            "content": "class User:\n    pass\n" + ("y" * 2000),
        },
    ]

    context, included = assemble_context(chunks, max_context_tokens=150)
    assert len(included) == 1
    assert included[0]["chunk_id"] == "c1"
    assert "CHUNK c1" in context


def test_verify_citations_flags_and_strips_invented_and_mismatched_revisions() -> None:
    chunks = [
        {
            "chunk_id": "real_1",
            "file_path": "auth/handlers.py",
            "symbol_name": "login",
            "line_start": 59,
            "line_end": 64,
            "revision_id": "rev_abc",
        },
        {
            "chunk_id": "stale_2",
            "file_path": "auth/models.py",
            "symbol_name": "User",
            "line_start": 1,
            "line_end": 10,
            "revision_id": "rev_old",
        },
    ]
    answer = "Login calls authenticate [citation: real_1] and fake [citation: ghost_99] and [citation: stale_2]."
    extracted = extract_citations(answer)
    cleaned, verified = verify_citations(answer, extracted, chunks, expected_revision_id="rev_abc")

    assert "[citation: real_1]" in cleaned
    assert "[citation: ghost_99]" not in cleaned
    assert "[citation: stale_2]" not in cleaned
    assert verified[0]["valid"] is True
    assert verified[1]["valid"] is False
    assert verified[2]["valid"] is False


@pytest.mark.asyncio
async def test_mock_llm_abstains_on_unrelated_question() -> None:
    provider = MockLLMProvider()
    prompt = (
        "Repository Revision: rev1\n"
        "Question: How is Kubernetes ingress TLS rotated?\n\n"
        "Retrieved Context Chunks:\n"
        "--- CHUNK c1 ---\n"
        "File: auth/handlers.py\n"
        "Symbol: hash_password (function)\n"
        "Lines: 10-15\n"
        "Content:\n"
        "def hash_password(password):\n    return pbkdf2_hmac('sha256', password)\n"
        "--- END CHUNK ---\n"
    )
    answer = await provider.generate(prompt)
    assert "don't have enough information" in answer.lower()


@pytest.mark.asyncio
async def test_openai_compatible_provider_parses_chat_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Answer [citation: c1]"}}]},
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    class PatchedClient(orig_client):  # type: ignore[misc]
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", PatchedClient)

    provider = OpenAICompatibleProvider(
        model_name="test-model", base_url="http://localhost:11434/v1", api_key="secret"
    )
    out = await provider.generate("hello", GenerationConfig(temperature=0.0, max_tokens=64))
    assert out == "Answer [citation: c1]"
