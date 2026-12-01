"""OpenAI-compatible HTTP LLM provider using httpx (supports local Ollama, vLLM, OpenAI, etc.)."""

import httpx

from .provider import BaseLLMProvider, GenerationConfig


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

    async def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> str:
        cfg = config or GenerationConfig()
        url = f"{self._base_url}/chat/completions"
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
            response = await client.post(url, json=payload, headers=headers)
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
        if not isinstance(content, str):
            raise RuntimeError("LLM endpoint response missing string message content")
        return content
