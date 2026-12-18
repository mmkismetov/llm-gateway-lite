"""Concrete provider adapters: Ollama (local live) and deterministic OpenAI/Anthropic mocks."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Literal

import httpx

from app.models import ChatCompletionRequest
from app.providers.base import ProviderAdapter, ProviderCapabilities, ProviderError, ProviderResponse

FailureMode = Literal["none", "429", "500", "400", "timeout"]


def _estimate_text_tokens(request: ChatCompletionRequest) -> int:
    total_chars = 0
    for msg in request.messages:
        if isinstance(msg.content, str):
            total_chars += len(msg.content)
        elif msg.content is not None:
            total_chars += len(str(msg.content))
    return max(1, total_chars // 4)


class OllamaProvider(ProviderAdapter):
    """Async HTTP adapter for local Ollama (/api/chat) zero-budget inference."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        name: str = "ollama",
        default_model: str = "qwen2.5:0.5b",
        supports_tools: bool = False,
        supports_json_mode: bool = True,
        max_context_tokens: int = 8_192,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client
        self.capabilities = ProviderCapabilities(
            supports_tools=supports_tools,
            supports_json_mode=supports_json_mode,
            max_context_tokens=max_context_tokens,
            default_model=default_model,
        )

    async def chat(self, request: ChatCompletionRequest) -> ProviderResponse:
        model = request.model or self.capabilities.default_model
        if model.startswith("ollama/"):
            model = model.removeprefix("ollama/")

        payload: dict[str, object] = {
            "model": model,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content if isinstance(m.content, str) else str(m.content or ""),
                }
                for m in request.messages
            ],
            "stream": False,
        }
        options: dict[str, object] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if options:
            payload["options"] = options
        if request.response_format and request.response_format.get("type") in (
            "json_object",
            "json_schema",
        ):
            payload["format"] = "json"

        start = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                status_code=504,
                retryable=True,
                message=f"Ollama request timed out: {exc}",
                provider_name=self.name,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                status_code=503,
                retryable=True,
                message=f"Ollama connection error: {exc}",
                provider_name=self.name,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0

        if resp.status_code == 429 or resp.status_code >= 500:
            raise ProviderError(
                status_code=resp.status_code,
                retryable=True,
                message=f"Ollama upstream error ({resp.status_code}): {resp.text}",
                provider_name=self.name,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                status_code=resp.status_code,
                retryable=False,
                message=f"Ollama client error ({resp.status_code}): {resp.text}",
                provider_name=self.name,
            )

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count", _estimate_text_tokens(request)))
        completion_tokens = int(data.get("eval_count", max(1, len(content) // 4)))

        return ProviderResponse(
            content=content,
            model=data.get("model", model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 3),
        )


class _BaseMockProvider(ProviderAdapter):
    """Deterministic configurable mock provider for zero-cost testing."""

    def __init__(
        self,
        *,
        name: str,
        capabilities: ProviderCapabilities,
        latency_ms: float = 0.0,
        fail_mode: FailureMode = "none",
        failure_sequence: list[FailureMode] | None = None,
        response_prefix: str = "Mock response",
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self.latency_ms = latency_ms
        self.fail_mode: FailureMode = fail_mode
        self._failure_queue: deque[FailureMode] = deque(failure_sequence or [])
        self.response_prefix = response_prefix
        self.call_count: int = 0

    def _next_mode(self) -> FailureMode:
        if self._failure_queue:
            return self._failure_queue.popleft()
        return self.fail_mode

    async def chat(self, request: ChatCompletionRequest) -> ProviderResponse:
        self.call_count += 1
        start = time.perf_counter()

        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)

        mode = self._next_mode()
        if mode == "429":
            raise ProviderError(
                status_code=429,
                retryable=True,
                message=f"{self.name} simulated rate limit (429)",
                provider_name=self.name,
            )
        if mode == "500":
            raise ProviderError(
                status_code=500,
                retryable=True,
                message=f"{self.name} simulated internal server error (500)",
                provider_name=self.name,
            )
        if mode == "timeout":
            raise ProviderError(
                status_code=504,
                retryable=True,
                message=f"{self.name} simulated timeout (504)",
                provider_name=self.name,
            )
        if mode == "400":
            raise ProviderError(
                status_code=400,
                retryable=False,
                message=f"{self.name} simulated bad request (400)",
                provider_name=self.name,
            )

        last_content = request.messages[-1].content or ""
        prompt_tokens = _estimate_text_tokens(request)
        reply = f"[{self.response_prefix}] Echo: {last_content}"
        completion_tokens = max(1, len(reply) // 4)
        if request.max_tokens is not None:
            completion_tokens = min(completion_tokens, request.max_tokens)

        elapsed_ms = max(self.latency_ms, (time.perf_counter() - start) * 1000.0)
        return ProviderResponse(
            content=reply,
            model=self.capabilities.default_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(elapsed_ms, 3),
        )


class MockOpenAIProvider(_BaseMockProvider):
    """Deterministic OpenAI-compatible mock provider."""

    def __init__(
        self,
        *,
        name: str = "openai-mock",
        default_model: str = "gpt-4o-mini",
        supports_tools: bool = True,
        supports_json_mode: bool = True,
        max_context_tokens: int = 128_000,
        latency_ms: float = 0.0,
        fail_mode: FailureMode = "none",
        failure_sequence: list[FailureMode] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            capabilities=ProviderCapabilities(
                supports_tools=supports_tools,
                supports_json_mode=supports_json_mode,
                max_context_tokens=max_context_tokens,
                default_model=default_model,
            ),
            latency_ms=latency_ms,
            fail_mode=fail_mode,
            failure_sequence=failure_sequence,
            response_prefix="openai-mock",
        )


class MockAnthropicProvider(_BaseMockProvider):
    """Deterministic Anthropic-compatible mock provider."""

    def __init__(
        self,
        *,
        name: str = "anthropic-mock",
        default_model: str = "claude-3-5-haiku",
        supports_tools: bool = True,
        supports_json_mode: bool = True,
        max_context_tokens: int = 200_000,
        latency_ms: float = 0.0,
        fail_mode: FailureMode = "none",
        failure_sequence: list[FailureMode] | None = None,
    ) -> None:
        super().__init__(
            name=name,
            capabilities=ProviderCapabilities(
                supports_tools=supports_tools,
                supports_json_mode=supports_json_mode,
                max_context_tokens=max_context_tokens,
                default_model=default_model,
            ),
            latency_ms=latency_ms,
            fail_mode=fail_mode,
            failure_sequence=failure_sequence,
            response_prefix="anthropic-mock",
        )
