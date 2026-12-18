"""OpenTelemetry tracing setup with safe no-op/console fallback for zero-budget dev."""

from __future__ import annotations

import os

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

_TRACING_CONFIGURED = False


def configure_tracing(
    *,
    service_name: str = "llm-gateway-lite",
    enable_console_exporter: bool | None = None,
) -> trace.Tracer:
    """Configure OpenTelemetry TracerProvider safely without requiring an OTLP collector."""
    global _TRACING_CONFIGURED

    if not _TRACING_CONFIGURED:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        use_console = (
            os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() == "true"
            if enable_console_exporter is None
            else enable_console_exporter
        )
        if use_console:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        _TRACING_CONFIGURED = True

    return trace.get_tracer(service_name)


def get_tracer(name: str = "llm-gateway-lite") -> trace.Tracer:
    """Return an OpenTelemetry tracer."""
    return trace.get_tracer(name)


def instrument_fastapi_app(app: FastAPI) -> None:
    """Attach OpenTelemetry FastAPI instrumentation idempotently."""
    if getattr(app.state, "_otel_instrumented", False):
        return
    FastAPIInstrumentor.instrument_app(app)
    app.state._otel_instrumented = True
