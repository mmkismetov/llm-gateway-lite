"""Base provider interface, capabilities, normalized response, and typed errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.models import ChatCompletionRequest


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Declarative capability metadata used to guard against unsafe fallback."""

    supports_tools: bool
    supports_json_mode: bool
    max_context_tokens: int
    default_model: str


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    """Normalized chat completion response across all LLM providers."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class ProviderError(Exception):
    """Typed upstream provider error distinguishing retryable vs non-retryable faults."""

    def __init__(
        self,
        *,
        status_code: int,
        retryable: bool,
        message: str,
        provider_name: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.message = message
        self.provider_name = provider_name


class ProviderAdapter(ABC):
    """Abstract base class for upstream LLM provider adapters."""

    name: str
    capabilities: ProviderCapabilities

    @abstractmethod
    async def chat(self, request: ChatCompletionRequest) -> ProviderResponse:
        """Execute a chat completion request and return a normalized response."""
