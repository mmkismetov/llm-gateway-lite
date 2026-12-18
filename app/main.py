"""FastAPI LLM Gateway application wiring auth, rate limiting, budget, routing, and observability."""

from __future__ import annotations

import math
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.budget.ledger import BudgetLedger, BudgetUnavailableError
from app.budget.pricing import calculate_cost_usd, estimate_max_cost_usd
from app.config import Settings, get_settings
from app.limiter.rate_limiter import DualBucketRateLimiter
from app.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
    TeamConfig,
    TokenUsage,
)
from app.observability.metrics import (
    observe_request_duration,
    record_fallback,
    record_request,
    record_tokens,
    render_metrics,
    set_budget_reserved,
    set_circuit_breaker_state,
)
from app.observability.tracing import configure_tracing, get_tracer, instrument_fastapi_app
from app.providers.adapters import (
    MockAnthropicProvider,
    MockOpenAIProvider,
    OllamaProvider,
)
from app.providers.base import ProviderAdapter, ProviderError
from app.routing.router import FallbackRouter, RoutingError


def _default_teams(settings: Settings) -> dict[str, TeamConfig]:
    """Default zero-budget development teams keyed by Bearer API key."""
    teams = [
        TeamConfig(
            team_id="team-alpha",
            api_key="sk-team-alpha",
            rpm_limit=settings.DEFAULT_RPM_LIMIT,
            tpm_limit=settings.DEFAULT_TPM_LIMIT,
            monthly_budget_usd=10.0,
            allowed_models=["gpt-4o-mini", "claude-3-5-haiku", "qwen2.5:0.5b"],
            require_tools=False,
        ),
        TeamConfig(
            team_id="team-beta",
            api_key="sk-team-beta",
            rpm_limit=settings.DEFAULT_RPM_LIMIT,
            tpm_limit=settings.DEFAULT_TPM_LIMIT,
            monthly_budget_usd=5.0,
            allowed_models=["gpt-4o-mini", "claude-3-5-haiku", "qwen2.5:0.5b"],
            require_tools=False,
        ),
    ]
    return {t.api_key: t for t in teams}


def _estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    total_chars = 0
    for msg in request.messages:
        if isinstance(msg.content, str):
            total_chars += len(msg.content)
        elif msg.content is not None:
            total_chars += len(str(msg.content))
    return max(1, total_chars // 4)


def _openai_error(
    *,
    status_code: int,
    message: str,
    error_type: str,
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = OpenAIErrorResponse(
        error=OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=param,
            code=code,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


def create_app(
    *,
    settings: Settings | None = None,
    redis_client: Redis | None = None,
    teams: list[TeamConfig] | None = None,
    router: FallbackRouter | None = None,
    providers: list[ProviderAdapter] | None = None,
    rate_limiter: DualBucketRateLimiter | None = None,
    budget_ledger: BudgetLedger | None = None,
    key_prefix: str = "",
) -> FastAPI:
    """Create and wire the FastAPI LLM Gateway application."""
    cfg = settings or get_settings()
    configure_tracing(service_name="llm-gateway-lite")
    tracer = get_tracer("llm-gateway-lite")

    owns_redis = redis_client is None
    redis_conn = redis_client or Redis.from_url(
        cfg.REDIS_URL,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
    )

    team_map: dict[str, TeamConfig] = (
        {t.api_key: t for t in teams} if teams is not None else _default_teams(cfg)
    )

    rl_prefix = f"{key_prefix}:rl" if key_prefix else "ratelimit"
    bg_prefix = f"{key_prefix}:bg" if key_prefix else "budget"

    limiter = rate_limiter or DualBucketRateLimiter(
        redis_conn,
        fail_closed=cfg.FAIL_CLOSED_ON_REDIS_ERROR,
        key_prefix=rl_prefix,
    )
    ledger = budget_ledger or BudgetLedger(
        redis_conn,
        fail_closed=cfg.FAIL_CLOSED_ON_REDIS_ERROR,
        key_prefix=bg_prefix,
    )

    provider_list = providers or [
        MockOpenAIProvider(),
        MockAnthropicProvider(),
        OllamaProvider(base_url=cfg.OLLAMA_URL),
    ]
    fallback_router = router or FallbackRouter(provider_list)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_redis:
            await redis_conn.aclose()

    app = FastAPI(title="LLM Gateway Lite", version="0.1.0", lifespan=lifespan)
    instrument_fastapi_app(app)

    app.state.settings = cfg
    app.state.redis = redis_conn
    app.state.teams = team_map
    app.state.rate_limiter = limiter
    app.state.budget_ledger = ledger
    app.state.router = fallback_router

    def _sync_cb_metrics() -> None:
        for p in provider_list:
            cb = fallback_router.circuit_breakers.get(p.name)
            set_circuit_breaker_state(provider=p.name, state=cb.state)

    @app.get("/health")
    async def health() -> JSONResponse:
        try:
            await redis_conn.ping()
        except RedisError:
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "redis": "unavailable"},
            )
        return JSONResponse(status_code=200, content={"status": "ok", "redis": "connected"})

    @app.get("/metrics")
    async def metrics() -> Response:
        _sync_cb_metrics()
        payload, content_type = render_metrics()
        return Response(content=payload, media_type=content_type)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        request_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:16]}"
        start_time = time.perf_counter()
        base_headers = {"X-Request-Id": request_id}

        with tracer.start_as_current_span("gateway.chat_completions") as span:
            span.set_attribute("gateway.request_id", request_id)
            span.set_attribute("gateway.model", body.model)

            # 1. Authenticate Bearer API key (fail-closed 401)
            if not authorization or not authorization.startswith("Bearer "):
                record_request(team="anonymous", provider="none", status=401)
                return _openai_error(
                    status_code=401,
                    message="Missing or malformed Authorization Bearer token",
                    error_type="authentication_error",
                    code="invalid_api_key",
                    headers=base_headers,
                )

            api_key = authorization.removeprefix("Bearer ").strip()
            team = team_map.get(api_key)
            if team is None:
                record_request(team="anonymous", provider="none", status=401)
                return _openai_error(
                    status_code=401,
                    message="Invalid team API key",
                    error_type="authentication_error",
                    code="invalid_api_key",
                    headers=base_headers,
                )

            span.set_attribute("gateway.team_id", team.team_id)

            if body.stream:
                record_request(team=team.team_id, provider="none", status=400)
                return _openai_error(
                    status_code=400,
                    message="Streaming is not supported in this MVP",
                    error_type="invalid_request_error",
                    param="stream",
                    code="unsupported_parameter",
                    headers=base_headers,
                )

            prompt_tokens = _estimate_prompt_tokens(body)
            estimated_total_tokens = prompt_tokens + (body.max_tokens or 256)

            # 2. Atomic dual-bucket RPM + TPM rate limit check
            with tracer.start_as_current_span("gateway.rate_limit"):
                rl = await limiter.check_and_consume(
                    team_id=team.team_id,
                    rpm_limit=team.rpm_limit,
                    tpm_limit=team.tpm_limit,
                    estimated_tokens=estimated_total_tokens,
                )

            if not rl.allowed:
                if rl.reason == "redis_unavailable":
                    record_request(team=team.team_id, provider="none", status=503)
                    return _openai_error(
                        status_code=503,
                        message="Rate limiter state store unavailable (fail-closed)",
                        error_type="server_error",
                        code="gateway_state_unavailable",
                        headers=base_headers,
                    )
                retry_after = str(max(1, math.ceil(rl.retry_after_seconds)))
                record_request(team=team.team_id, provider="none", status=429)
                return _openai_error(
                    status_code=429,
                    message=f"Rate limit exceeded ({rl.reason})",
                    error_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    headers={
                        **base_headers,
                        "Retry-After": retry_after,
                        "X-RateLimit-Remaining-Requests": str(int(rl.remaining_rpm)),
                        "X-RateLimit-Remaining-Tokens": str(int(rl.remaining_tpm)),
                    },
                )

            # 3. Atomic pre-request budget reservation
            estimated_cost = estimate_max_cost_usd(
                body.model,
                prompt_tokens=prompt_tokens,
                max_tokens=body.max_tokens,
            )
            with tracer.start_as_current_span("gateway.budget_reserve"):
                reservation = await ledger.reserve(
                    team_id=team.team_id,
                    request_id=request_id,
                    estimated_cost_usd=estimated_cost,
                    budget_limit_usd=team.monthly_budget_usd,
                )

            if not reservation.allowed:
                if reservation.reason == "redis_unavailable":
                    record_request(team=team.team_id, provider="none", status=503)
                    return _openai_error(
                        status_code=503,
                        message="Budget ledger unavailable (fail-closed)",
                        error_type="server_error",
                        code="gateway_state_unavailable",
                        headers=base_headers,
                    )
                record_request(team=team.team_id, provider="none", status=429)
                return _openai_error(
                    status_code=429,
                    message="Team monthly budget exceeded",
                    error_type="insufficient_quota",
                    code="budget_exceeded",
                    headers={
                        **base_headers,
                        "X-Budget-Remaining": f"{reservation.remaining_usd:.6f}",
                    },
                )

            set_budget_reserved(team=team.team_id, reserved_usd=reservation.reserved_usd)

            # 4. Capability-aware fallback routing with circuit breaker
            try:
                with tracer.start_as_current_span("gateway.route"):
                    routing_result = await fallback_router.route(
                        body,
                        require_tools=team.require_tools or bool(body.tools),
                        estimated_prompt_tokens=prompt_tokens,
                    )
            except (ProviderError, RoutingError) as err:
                _sync_cb_metrics()
                try:
                    rb = await ledger.rollback(team_id=team.team_id, request_id=request_id)
                    set_budget_reserved(team=team.team_id, reserved_usd=rb.reserved_usd)
                except BudgetUnavailableError:
                    pass

                status_code = err.status_code
                err_code = getattr(err, "code", "upstream_error")
                record_request(team=team.team_id, provider="none", status=status_code)
                observe_request_duration(
                    provider="none", duration_seconds=time.perf_counter() - start_time
                )
                return _openai_error(
                    status_code=status_code,
                    message=err.message,
                    error_type="upstream_error" if status_code >= 500 else "invalid_request_error",
                    code=err_code,
                    headers=base_headers,
                )

            _sync_cb_metrics()

            # 5. Actual-usage budget commit reconciliation
            prov_resp = routing_result.response
            actual_cost = calculate_cost_usd(
                prov_resp.model,
                prompt_tokens=prov_resp.prompt_tokens,
                completion_tokens=prov_resp.completion_tokens,
            )
            with tracer.start_as_current_span("gateway.budget_commit"):
                commit_res = await ledger.commit(
                    team_id=team.team_id,
                    request_id=request_id,
                    actual_cost_usd=actual_cost,
                )

            remaining_usd = max(
                0.0, team.monthly_budget_usd - commit_res.spent_usd - commit_res.reserved_usd
            )
            set_budget_reserved(team=team.team_id, reserved_usd=commit_res.reserved_usd)

            # 6. Observability metrics & span attributes
            provider_used = routing_result.provider_used
            record_request(team=team.team_id, provider=provider_used, status=200)
            record_tokens(
                team=team.team_id,
                provider=provider_used,
                prompt_tokens=prov_resp.prompt_tokens,
                completion_tokens=prov_resp.completion_tokens,
            )
            if routing_result.fallback_triggered:
                record_fallback(team=team.team_id, provider=provider_used)
            observe_request_duration(
                provider=provider_used, duration_seconds=time.perf_counter() - start_time
            )

            span.set_attribute("gateway.provider_used", provider_used)
            span.set_attribute("gateway.fallback_triggered", routing_result.fallback_triggered)

            completion = ChatCompletionResponse(
                id=f"chatcmpl-{request_id}",
                created=int(time.time()),
                model=prov_resp.model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=prov_resp.content),
                        finish_reason="stop",
                    )
                ],
                usage=TokenUsage(
                    prompt_tokens=prov_resp.prompt_tokens,
                    completion_tokens=prov_resp.completion_tokens,
                    total_tokens=prov_resp.prompt_tokens + prov_resp.completion_tokens,
                ),
            )

            return JSONResponse(
                status_code=200,
                content=completion.model_dump(),
                headers={
                    **base_headers,
                    "X-Provider-Used": provider_used,
                    "X-Fallback-Triggered": "true" if routing_result.fallback_triggered else "false",
                    "X-Budget-Remaining": f"{remaining_usd:.6f}",
                    "X-RateLimit-Remaining-Requests": str(int(rl.remaining_rpm)),
                    "X-RateLimit-Remaining-Tokens": str(int(rl.remaining_tpm)),
                },
            )

    return app


app = create_app()
