"""Prometheus metrics registry and helpers for the LLM Gateway."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.routing.circuit_breaker import CircuitState

CIRCUIT_STATE_NUMERIC: dict[CircuitState, int] = {
    CircuitState.CLOSED: 0,
    CircuitState.OPEN: 1,
    CircuitState.HALF_OPEN: 2,
}

GATEWAY_REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total LLM gateway chat completion requests",
    labelnames=("team", "provider", "status"),
)

GATEWAY_TOKENS_TOTAL = Counter(
    "gateway_tokens_total",
    "Total tokens processed by team, provider, and direction (prompt/completion)",
    labelnames=("team", "provider", "type"),
)

GATEWAY_BUDGET_RESERVED_USD = Gauge(
    "gateway_budget_reserved_usd",
    "Current in-flight reserved budget in USD per team",
    labelnames=("team",),
)

GATEWAY_FALLBACK_TOTAL = Counter(
    "gateway_fallback_total",
    "Total requests that triggered fallback routing",
    labelnames=("team", "provider"),
)

GATEWAY_CIRCUIT_BREAKER_STATE = Gauge(
    "gateway_circuit_breaker_state",
    "Circuit breaker state per provider (0=closed, 1=open, 2=half_open)",
    labelnames=("provider",),
)

GATEWAY_REQUEST_DURATION_SECONDS = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end gateway request latency in seconds",
    labelnames=("provider",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)


def record_request(*, team: str, provider: str, status: int | str) -> None:
    GATEWAY_REQUESTS_TOTAL.labels(team=team, provider=provider, status=str(status)).inc()


def record_tokens(*, team: str, provider: str, prompt_tokens: int, completion_tokens: int) -> None:
    if prompt_tokens > 0:
        GATEWAY_TOKENS_TOTAL.labels(team=team, provider=provider, type="prompt").inc(prompt_tokens)
    if completion_tokens > 0:
        GATEWAY_TOKENS_TOTAL.labels(team=team, provider=provider, type="completion").inc(
            completion_tokens
        )


def set_budget_reserved(*, team: str, reserved_usd: float) -> None:
    GATEWAY_BUDGET_RESERVED_USD.labels(team=team).set(reserved_usd)


def record_fallback(*, team: str, provider: str) -> None:
    GATEWAY_FALLBACK_TOTAL.labels(team=team, provider=provider).inc()


def set_circuit_breaker_state(*, provider: str, state: CircuitState) -> None:
    GATEWAY_CIRCUIT_BREAKER_STATE.labels(provider=provider).set(CIRCUIT_STATE_NUMERIC[state])


def observe_request_duration(*, provider: str, duration_seconds: float) -> None:
    GATEWAY_REQUEST_DURATION_SECONDS.labels(provider=provider).observe(max(0.0, duration_seconds))


def render_metrics() -> tuple[bytes, str]:
    """Return Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
