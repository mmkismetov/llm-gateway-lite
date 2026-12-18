"""Unit tests for provider adapters, circuit breaker, and capability-aware fallback router."""

from __future__ import annotations

import httpx
import pytest

from app.models import ChatCompletionRequest, ChatMessage
from app.providers.adapters import (
    MockAnthropicProvider,
    MockOpenAIProvider,
    OllamaProvider,
)
from app.providers.base import ProviderError
from app.routing.circuit_breaker import CircuitBreakerRegistry, CircuitState
from app.routing.router import (
    CapabilityMismatchError,
    FallbackRouter,
)


def _sample_request(
    *,
    model: str = "gpt-4o-mini",
    content: str = "Explain circuit breakers briefly.",
    tools: list[dict] | None = None,
    response_format: dict | None = None,
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        max_tokens=128,
        tools=tools,
        response_format=response_format,
    )


@pytest.mark.asyncio
async def test_primary_succeeds_without_fallback() -> None:
    """When primary succeeds, router returns primary response with fallback_triggered=False."""
    primary = MockOpenAIProvider()
    secondary = MockAnthropicProvider()
    router = FallbackRouter([primary, secondary])

    result = await router.route(_sample_request())

    assert result.provider_used == "openai-mock"
    assert result.fallback_triggered is False
    assert primary.call_count == 1
    assert secondary.call_count == 0
    assert result.skipped_reasons == {}
    assert len(result.attempts) == 1
    assert result.attempts[0].status == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_mode", ["429", "500", "timeout"])
async def test_primary_retryable_error_triggers_fallback(fail_mode: str) -> None:
    """Primary 429/500/timeout fails over cleanly to secondary with fallback_triggered=True."""
    primary = MockOpenAIProvider(fail_mode=fail_mode)  # type: ignore[arg-type]
    secondary = MockAnthropicProvider()
    router = FallbackRouter([primary, secondary])

    result = await router.route(_sample_request())

    assert result.provider_used == "anthropic-mock"
    assert result.fallback_triggered is True
    assert primary.call_count == 1
    assert secondary.call_count == 1
    assert result.attempts[0].provider == "openai-mock"
    assert result.attempts[0].status == "error"
    assert result.attempts[1].provider == "anthropic-mock"
    assert result.attempts[1].status == "success"


@pytest.mark.asyncio
async def test_circuit_breaker_trips_skips_primary_and_recovers_after_cooldown() -> None:
    """Repeated failures trip CB (OPEN), skip primary immediately, and recover after cooldown."""
    now = 1_000.0

    def fake_clock() -> float:
        return now

    cb_registry = CircuitBreakerRegistry(
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=fake_clock,
    )
    primary = MockOpenAIProvider(fail_mode="500")
    secondary = MockAnthropicProvider()
    router = FallbackRouter([primary, secondary], circuit_breakers=cb_registry)

    # 1st & 2nd failures trip primary's circuit breaker (failure_threshold=2)
    r1 = await router.route(_sample_request())
    r2 = await router.route(_sample_request())
    assert r1.provider_used == "anthropic-mock"
    assert r2.provider_used == "anthropic-mock"
    assert primary.call_count == 2
    assert cb_registry.get("openai-mock").state == CircuitState.OPEN

    # 3rd request skips primary immediately without calling it
    r3 = await router.route(_sample_request())
    assert r3.provider_used == "anthropic-mock"
    assert r3.fallback_triggered is True
    assert primary.call_count == 2  # NOT called while OPEN
    assert r3.skipped_reasons.get("openai-mock") == "circuit_open"

    # Advance past cooldown -> HALF_OPEN probe succeeds and closes circuit
    now += 31.0
    assert cb_registry.get("openai-mock").state == CircuitState.HALF_OPEN
    primary.fail_mode = "none"

    r4 = await router.route(_sample_request())
    assert r4.provider_used == "openai-mock"
    assert r4.fallback_triggered is False
    assert primary.call_count == 3
    assert cb_registry.get("openai-mock").state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_capability_mismatch_blocks_unsafe_fallback() -> None:
    """When primary fails and fallback lacks required tools, unsafe fallback is blocked."""
    primary = MockOpenAIProvider(supports_tools=True, fail_mode="500")
    fallback_no_tools = MockAnthropicProvider(
        name="ollama-basic",
        supports_tools=False,
        supports_json_mode=False,
        max_context_tokens=4_096,
    )
    router = FallbackRouter([primary, fallback_no_tools])

    with pytest.raises(CapabilityMismatchError) as exc_info:
        await router.route(_sample_request(), require_tools=True)

    err = exc_info.value
    assert err.status_code == 503
    assert err.code == "no_capable_fallback"
    assert fallback_no_tools.call_count == 0
    assert err.skipped_reasons["ollama-basic"] == "capability_mismatch:tools_unsupported"


@pytest.mark.asyncio
async def test_context_and_json_mode_capability_guard() -> None:
    """Fallback lacking json_mode or max_context_tokens is skipped cleanly."""
    primary = MockOpenAIProvider(fail_mode="429", max_context_tokens=128_000)
    small_fallback = MockAnthropicProvider(
        name="small-local",
        supports_json_mode=True,
        max_context_tokens=2_048,
    )
    router = FallbackRouter([primary, small_fallback])

    with pytest.raises(CapabilityMismatchError) as exc_info:
        await router.route(
            _sample_request(response_format={"type": "json_object"}),
            estimated_prompt_tokens=10_000,
        )

    assert small_fallback.call_count == 0
    assert "context_exceeded" in exc_info.value.skipped_reasons["small-local"]


@pytest.mark.asyncio
async def test_non_retryable_client_error_does_not_fallback_or_trip_cb() -> None:
    """A 400 client error propagates immediately without failing over or tripping CB."""
    cb_registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=30.0)
    primary = MockOpenAIProvider(fail_mode="400")
    secondary = MockAnthropicProvider()
    router = FallbackRouter([primary, secondary], circuit_breakers=cb_registry)

    with pytest.raises(ProviderError) as exc_info:
        await router.route(_sample_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert secondary.call_count == 0
    assert cb_registry.get("openai-mock").state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_ollama_provider_normalizes_response() -> None:
    """OllamaProvider calls /api/chat and normalizes usage and content cleanly."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:0.5b",
                "message": {"role": "assistant", "content": "Local Ollama reply"},
                "prompt_eval_count": 14,
                "eval_count": 6,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(base_url="http://localhost:11434", client=client)
        resp = await provider.chat(_sample_request(model="qwen2.5:0.5b"))

    assert resp.content == "Local Ollama reply"
    assert resp.model == "qwen2.5:0.5b"
    assert resp.prompt_tokens == 14
    assert resp.completion_tokens == 6
    assert resp.latency_ms >= 0.0
