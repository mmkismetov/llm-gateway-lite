"""Pydantic schemas for OpenAI-compatible chat completions and team config."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in a chat completion conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request payload."""

    model: str = Field(..., min_length=1)
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    stream: bool = False
    user: str | None = None


class TokenUsage(BaseModel):
    """Token accounting returned with a chat completion."""

    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)


class ChatCompletionChoice(BaseModel):
    """Single completion choice in an OpenAI-compatible response."""

    index: int = Field(default=0, ge=0)
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible /v1/chat/completions response payload."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: TokenUsage


class OpenAIErrorDetail(BaseModel):
    """Inner error object matching OpenAI API error responses."""

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    """Top-level OpenAI-compatible error envelope."""

    error: OpenAIErrorDetail


class TeamConfig(BaseModel):
    """Per-team authentication, rate limits, budget, and routing policy."""

    team_id: str = Field(..., min_length=1)
    api_key: str = Field(..., min_length=1)
    rpm_limit: int = Field(..., gt=0)
    tpm_limit: int = Field(..., gt=0)
    monthly_budget_usd: float = Field(..., ge=0.0)
    allowed_models: list[str] = Field(default_factory=list)
    require_tools: bool = False
