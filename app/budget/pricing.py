"""Per-model token pricing table and worst-case cost estimator."""

from __future__ import annotations

from dataclasses import dataclass

TOKENS_PER_MILLION = 1_000_000.0
DEFAULT_MAX_COMPLETION_TOKENS = 1_024


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Per-million-token pricing in USD for a model."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Default pricing table (USD per 1M tokens) covering OpenAI-mock,
# Anthropic-mock, and local Ollama models ($0 default, overrideable).
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI / OpenAI-mock models
    "gpt-4o-mini": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gpt-4o": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
    "openai-mock": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    # Anthropic / Anthropic-mock models
    "claude-3-5-haiku": ModelPricing(input_per_1m_usd=0.80, output_per_1m_usd=4.00),
    "claude-3-5-sonnet": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "anthropic-mock": ModelPricing(input_per_1m_usd=0.80, output_per_1m_usd=4.00),
    # Local Ollama models ($0 real cost; can be overridden with a virtual rate)
    "ollama": ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
    "qwen2.5:0.5b": ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
    "llama3.2:1b": ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
    "llama3": ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
}

# Conservative fallback pricing for unrecognized model names so budgets are not under-reserved.
FALLBACK_MODEL_PRICING = ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00)


def get_model_pricing(
    model: str,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Look up pricing for a model, falling back to a conservative default."""
    table = DEFAULT_MODEL_PRICING if pricing_table is None else pricing_table
    if model in table:
        return table[model]
    if model.startswith("ollama/"):
        base = model.removeprefix("ollama/")
        return table.get(base, table.get("ollama", ModelPricing(0.0, 0.0)))
    return FALLBACK_MODEL_PRICING


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Compute exact USD cost for actual prompt and completion token counts."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    pricing = get_model_pricing(model, pricing_table=pricing_table)
    input_cost = (prompt_tokens / TOKENS_PER_MILLION) * pricing.input_per_1m_usd
    output_cost = (completion_tokens / TOKENS_PER_MILLION) * pricing.output_per_1m_usd
    return round(input_cost + output_cost, 6)


def estimate_max_cost_usd(
    model: str,
    prompt_tokens: int,
    max_tokens: int | None = None,
    *,
    default_max_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Conservatively estimate worst-case request cost before calling upstream."""
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be non-negative")
    worst_completion = default_max_tokens if max_tokens is None else max_tokens
    if worst_completion < 0:
        raise ValueError("max_tokens must be non-negative")
    return calculate_cost_usd(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=worst_completion,
        pricing_table=pricing_table,
    )
