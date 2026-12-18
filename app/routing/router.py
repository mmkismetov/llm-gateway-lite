"""Capability-aware fallback router with per-provider circuit breaking."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.models import ChatCompletionRequest
from app.providers.base import ProviderAdapter, ProviderError, ProviderResponse
from app.routing.circuit_breaker import CircuitBreakerRegistry


@dataclass(frozen=True, slots=True)
class RoutingAttempt:
    """Single provider attempt recorded in the routing trace."""

    provider: str
    status: str  # "success" | "error" | "skipped"
    detail: str


@dataclass(frozen=True, slots=True)
class RoutingResult:
    """Successful routing outcome with full routing trace metadata."""

    response: ProviderResponse
    provider_used: str
    fallback_triggered: bool
    attempts: list[RoutingAttempt] = field(default_factory=list)
    skipped_reasons: dict[str, str] = field(default_factory=dict)


class RoutingError(Exception):
    """Base error raised when no provider can fulfill a request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        code: str = "routing_failed",
        attempts: list[RoutingAttempt] | None = None,
        skipped_reasons: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.attempts = attempts or []
        self.skipped_reasons = skipped_reasons or {}


class CapabilityMismatchError(RoutingError):
    """Raised when fallback is blocked because no remaining provider meets capabilities."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[RoutingAttempt] | None = None,
        skipped_reasons: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            code="no_capable_fallback",
            attempts=attempts,
            skipped_reasons=skipped_reasons,
        )


class AllProvidersFailedError(RoutingError):
    """Raised when all capable providers failed or had open circuits."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[RoutingAttempt] | None = None,
        skipped_reasons: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            code="all_providers_failed",
            attempts=attempts,
            skipped_reasons=skipped_reasons,
        )


def _request_needs_json_mode(request: ChatCompletionRequest) -> bool:
    if not request.response_format:
        return False
    return request.response_format.get("type") in ("json_object", "json_schema")


def _check_capability_mismatch(
    provider: ProviderAdapter,
    *,
    require_tools: bool,
    json_mode: bool,
    estimated_prompt_tokens: int,
) -> str | None:
    caps = provider.capabilities
    if require_tools and not caps.supports_tools:
        return "capability_mismatch:tools_unsupported"
    if json_mode and not caps.supports_json_mode:
        return "capability_mismatch:json_mode_unsupported"
    if estimated_prompt_tokens > caps.max_context_tokens:
        return (
            f"capability_mismatch:context_exceeded"
            f"({estimated_prompt_tokens}>{caps.max_context_tokens})"
        )
    return None


class FallbackRouter:
    """Routes requests across an ordered provider chain with circuit breaking and capability checks."""

    def __init__(
        self,
        providers: list[ProviderAdapter],
        *,
        circuit_breakers: CircuitBreakerRegistry | None = None,
    ) -> None:
        if not providers:
            raise ValueError("FallbackRouter requires at least one provider")
        self._providers = list(providers)
        self._circuit_breakers = circuit_breakers or CircuitBreakerRegistry()

    @property
    def circuit_breakers(self) -> CircuitBreakerRegistry:
        return self._circuit_breakers

    async def route(
        self,
        request: ChatCompletionRequest,
        *,
        require_tools: bool = False,
        json_mode: bool = False,
        estimated_prompt_tokens: int = 0,
    ) -> RoutingResult:
        """Select and invoke providers in order, failing over safely on retryable errors."""
        effective_tools = require_tools or bool(request.tools)
        effective_json = json_mode or _request_needs_json_mode(request)

        attempts: list[RoutingAttempt] = []
        skipped_reasons: dict[str, str] = {}
        had_capability_mismatch = False

        for idx, provider in enumerate(self._providers):
            mismatch = _check_capability_mismatch(
                provider,
                require_tools=effective_tools,
                json_mode=effective_json,
                estimated_prompt_tokens=estimated_prompt_tokens,
            )
            if mismatch is not None:
                had_capability_mismatch = True
                skipped_reasons[provider.name] = mismatch
                attempts.append(
                    RoutingAttempt(provider=provider.name, status="skipped", detail=mismatch)
                )
                continue

            cb = self._circuit_breakers.get(provider.name)
            if not cb.allow_request():
                reason = "circuit_open"
                skipped_reasons[provider.name] = reason
                attempts.append(
                    RoutingAttempt(provider=provider.name, status="skipped", detail=reason)
                )
                continue

            try:
                response = await provider.chat(request)
            except ProviderError as err:
                attempts.append(
                    RoutingAttempt(
                        provider=provider.name,
                        status="error",
                        detail=f"{err.status_code}: {err.message}",
                    )
                )
                if not err.retryable:
                    # Non-retryable client errors (e.g., 400/422) do not trip CB or trigger fallback.
                    raise
                cb.record_failure()
                continue

            cb.record_success()
            attempts.append(
                RoutingAttempt(provider=provider.name, status="success", detail=response.model)
            )
            return RoutingResult(
                response=response,
                provider_used=provider.name,
                fallback_triggered=(idx > 0),
                attempts=attempts,
                skipped_reasons=skipped_reasons,
            )

        if had_capability_mismatch:
            raise CapabilityMismatchError(
                "No capable fallback provider available for requested capabilities",
                attempts=attempts,
                skipped_reasons=skipped_reasons,
            )

        raise AllProvidersFailedError(
            "All eligible upstream providers failed or have open circuits",
            attempts=attempts,
            skipped_reasons=skipped_reasons,
        )
