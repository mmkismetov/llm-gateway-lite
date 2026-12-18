# PLAN.md — LLM Gateway with Fallback Routing & Atomic Budget Control (Zero-Budget MVP)

## 1. Overview & Goal

Build a zero-budget, production-patterned OpenAI-compatible LLM Gateway (`POST /v1/chat/completions`) that sits between internal client teams and multiple LLM providers. The gateway enforces:

- **Per-team authentication** via Bearer API keys.
- **Dual-bucket rate limiting (RPM + TPM)** atomically in Redis.
- **Atomic budget control** (pre-call worst-case reservation + post-call actual usage reconciliation) in Redis.
- **Capability-aware fallback routing & circuit breaking** across an OpenAI-compatible mock provider, an Anthropic-compatible mock provider, and a local **Ollama** instance.
- **Full observability** via OpenTelemetry traces, Prometheus metrics (`/metrics`), and a provisioned Grafana dashboard.

Everything runs locally at **$0 API cost** using Docker Compose, local mock HTTP providers, and Ollama.

### Tech Stack

- **Runtime & Web**: Python 3.12, FastAPI, Uvicorn, Pydantic v2, `httpx` (async)
- **State & Atomicity**: Redis 7 with server-side Lua scripts (`redis.asyncio`)
- **Observability**: OpenTelemetry Python SDK, `prometheus-client`, Prometheus, Grafana
- **Local LLM**: Ollama (e.g., `qwen2.5:0.5b` or `llama3.2:1b` for fast, low-RAM local inference)
- **Infrastructure & Testing**: Docker Compose, `pytest`, `pytest-asyncio`, `respx` / local FastAPI mock servers

---

## 2. Inputs & Outputs

### 2.1 Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completion proxy |
| `GET` | `/health` | Liveness probe (process up) |
| `GET` | `/ready` | Readiness probe (verifies Redis ping; returns `503` if Redis is down) |
| `GET` | `/metrics` | Prometheus scrape endpoint |

### 2.2 Authentication & Request Contract

- **Auth Header**: `Authorization: Bearer <team_key>`
  - Missing or invalid key → `401 Unauthorized` (OpenAI-compatible error envelope).
  - Keys map to a team configuration (`team_id`, `rpm_limit`, `tpm_limit`, `budget_usd_limit`, `allowed_models`).
- **Request Body** (OpenAI Chat Completions subset):

```json
{
  "model": "gpt-4o-mini",
  "messages": [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Summarize circuit breakers in one sentence."}
  ],
  "max_tokens": 256,
  "temperature": 0.2,
  "tools": [],
  "response_format": {"type": "text"},
  "stream": false
}
```

> **MVP Scope Note**: Non-streaming (`"stream": false`) is the primary contract for atomic post-call token reconciliation. Requests with `"stream": true` return `400 Bad Request` (`unsupported_parameter`) in this MVP.

### 2.3 Response Contract

- **Body**: Standard OpenAI `chat.completion` JSON response normalized across all upstream providers (OpenAI-mock, Anthropic-mock, Ollama), including `id`, `object`, `created`, `model`, `choices`, and `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- **Error Body**: Standard OpenAI error envelope:

```json
{
  "error": {
    "message": "Team budget exceeded",
    "type": "insufficient_quota",
    "param": null,
    "code": "budget_exceeded"
  }
}
```

- **Custom Debug & Routing Response Headers**:

| Header | Example Value | Description |
| --- | --- | --- |
| `X-Request-Id` | `req_01J...` | Correlation ID propagated into logs and OTel spans |
| `X-Provider-Used` | `openai-mock` / `anthropic-mock` / `ollama` | Upstream provider that fulfilled the request |
| `X-Model-Used` | `qwen2.5:0.5b` | Concrete upstream model name invoked |
| `X-Fallback-Triggered` | `true` / `false` | Whether a non-primary provider was used |
| `X-Budget-Remaining` | `4.872500` | Team's remaining USD budget after reconciliation (6 decimal places) |
| `X-RateLimit-Remaining-Requests` | `59` | Remaining RPM tokens in current window |
| `X-RateLimit-Remaining-Tokens` | `98400` | Remaining TPM tokens in current window |
| `Retry-After` | `12` | Included on `429` responses (seconds until bucket refill) |

---

## 3. Edge Cases & Failure Modes

### 3.1 Concurrent Requests Racing on Team Budget
- **Problem**: 20 concurrent requests arrive for a team with \$0.10 remaining. Naive `GET → check → SET` allows all 20 through, causing negative budget overspend.
- **Design**:
  - Store team balances in Redis as **integer micro-dollars** (`1 USD = 1_000_000 micro_usd`) to avoid floating-point drift.
  - **Pre-call atomic Lua (`reserve_budget.lua`)**: Estimates worst-case cost from `estimated_prompt_tokens` + `max_tokens` (capped by model default) using the highest-cost eligible route, atomically checks `spent + reserved + estimate <= limit`, and increments `reserved` + records a per-request reservation key with a safety TTL (e.g., 120s).
  - **Post-call atomic Lua (`reconcile_budget.lua`)**: Atomically releases the reservation (`reserved -= estimate`), adds `actual_cost` to `spent`, and deletes the reservation key (idempotent via reservation key check). On upstream failure (no billable response), `actual_cost = 0` so the full reservation is refunded.

### 3.2 RPM vs. TPM Spike
- **Problem**: Either many tiny requests hit RPM while TPM is low, or a single large-context request hits TPM while RPM is low. Checking them in two separate Redis calls can consume an RPM slot even when TPM rejects the request.
- **Design**:
  - **Single atomic Lua script (`rate_limit_dual.lua`)** implementing dual token buckets (or sliding-window counters) for `rpm` and `tpm` in one Redis round-trip.
  - Both buckets must have sufficient capacity (`rpm >= 1` and `tpm >= estimated_tokens`) before **either** is decremented.
  - If either fails, neither bucket is mutated, and the script returns which limit triggered (`rpm` vs `tpm`) plus `retry_after_seconds` → HTTP `429 Too Many Requests`.
  - Optional post-call TPM reconciliation adjusts the TPM bucket if actual tokens differ materially from estimated tokens.

### 3.3 Primary Provider 429 / 500 / Timeout
- **Problem**: Primary provider returns `429`, `500`/`502`/`503`/`504`, connection error, or exceeds per-attempt timeout (e.g., 5s).
- **Design**:
  - Distinguish **retryable/failover-eligible** errors (`429`, `5xx`, connect/read timeout) from **non-retryable client errors** (`400`, `401`, `403`, `422` — returned immediately without failing over or tripping the circuit breaker).
  - Each provider has a **Circuit Breaker** (`CLOSED` → `OPEN` after $N$ consecutive failures or error rate threshold within a sliding window → `HALF_OPEN` after cooldown `T` seconds allowing 1 probe request).
  - When the primary provider fails with a retryable error or its circuit is `OPEN`, the router immediately falls over to the next eligible provider and sets `X-Fallback-Triggered: true`.
  - If all eligible providers fail or have open circuits, refund the budget reservation and return `503 Service Unavailable`.

### 3.4 Capability Mismatch Preventing Unsafe Fallback
- **Problem**: A request requires `tools` (function calling), `response_format: {type: "json_schema"}`, or exceeds a fallback model's `max_context_tokens`. Falling back to a provider/model that lacks that capability would silently drop tool calls or corrupt output.
- **Design**:
  - Maintain a declarative **Provider/Model Capability Matrix** (e.g., `supports_tools`, `supports_json_schema`, `max_context_tokens`, `input_cost_per_1m`, `output_cost_per_1m`).
  - Before attempting failover, filter candidate routes against the request's required capabilities.
  - If the primary provider fails and no remaining fallback supports the required capabilities, **do not perform an unsafe fallback**; release the budget reservation and return `503 Service Unavailable` with error code `no_capable_fallback` (or `422` if no configured provider supports the requested capability at all).

### 3.5 Redis Unavailable → Fail-Closed
- **Problem**: Redis crashes, times out, or refuses connections. Allowing traffic through would bypass rate limits and budget caps (unbounded spend risk).
- **Design**:
  - All Redis operations use tight timeouts (e.g., `socket_connect_timeout=0.5s`, `socket_timeout=0.5s`).
  - Any `RedisError` during rate-limit check or budget reservation immediately aborts the request **before** calling any LLM provider, increments `gateway_redis_errors_total`, and returns `503 Service Unavailable` (`code: "gateway_state_unavailable"`).
  - `/ready` also returns `503` while Redis is unreachable.

---

## 4. Step-by-Step Implementation Plan (6 Atomic Steps)

### Step 1: Project Skeleton, Config, Team Auth & OpenAI-Compatible Schemas
- **Scope**:
  - Initialize `pyproject.toml` (Python 3.12, FastAPI, Pydantic v2, `httpx`, `redis`, `opentelemetry-*`, `prometheus-client`, `pytest`, `pytest-asyncio`, `respx`).
  - Implement typed settings (`config.py`) loading team keys, rate limits, budgets, and routing/capability config from YAML/JSON + env vars.
  - Implement Bearer auth dependency (`auth.py`) and OpenAI-compatible request/response/error Pydantic models (`schemas.py`).
  - Wire FastAPI app (`main.py`) with `/health`, `/ready`, `/v1/chat/completions` stub, `X-Request-Id` middleware, and OpenAI error exception handlers.
- **TDD Acceptance Criteria**:
  - Missing/invalid `Authorization` header returns `401` with OpenAI error envelope.
  - Valid team key passes auth and attaches `TeamConfig` to request context.
  - Invalid request body or `stream: true` returns `400`/`422` in OpenAI error envelope.
  - `/health` returns `200 {"status": "ok"}`.
- **Verification Command**:
  ```bash
  pytest tests/unit/test_auth_and_schemas.py -v
  ```

### Step 2: Provider Adapters, Local Mock Providers & Ollama Integration
- **Scope**:
  - Define abstract `LLMProvider` interface returning a normalized `ProviderResponse` (OpenAI-format payload + token usage + latency).
  - Implement 3 concrete adapters:
    1. `OpenAICompatAdapter` (calls OpenAI-compatible mock server).
    2. `AnthropicCompatAdapter` (translates OpenAI messages/tools → Anthropic `/v1/messages` format and normalizes response + `input_tokens`/`output_tokens` back to OpenAI format).
    3. `OllamaAdapter` (calls local Ollama `/api/chat` or `/v1/chat/completions`, maps `prompt_eval_count`/`eval_count` to `usage`).
  - Build lightweight, deterministic local mock servers (`mocks/openai_mock.py`, `mocks/anthropic_mock.py`) controllable via headers/query params to simulate `200`, `429`, `500`, `400`, and artificial latency for $0 testing.
- **TDD Acceptance Criteria**:
  - All 3 adapters normalize responses into identical OpenAI `chat.completion` schema with accurate `usage` fields.
  - `AnthropicCompatAdapter` correctly maps system prompts and `input_tokens`/`output_tokens` → `prompt_tokens`/`completion_tokens`.
  - Provider HTTP errors are classified into `RetryableProviderError` (`429`, `5xx`, timeout) vs `NonRetryableProviderError` (`400`, `401`, `422`).
  - Optional live Ollama smoke test succeeds against local Ollama when running.
- **Verification Command**:
  ```bash
  pytest tests/unit/test_providers.py -v
  # Optional live Ollama check (when Ollama is running locally):
  pytest tests/integration/test_ollama_live.py -m ollama -v
  ```

### Step 3: Atomic Dual-Bucket Rate Limiting (RPM + TPM) via Redis Lua
- **Scope**:
  - Write `lua/rate_limit_dual.lua` implementing atomic dual token-bucket (RPM + TPM) check-and-consume in a single Redis `EVALSHA` call.
  - Implement `TokenEstimator` (fast heuristic/tiktoken-free or `tiktoken` local estimator for prompt tokens + `max_tokens`).
  - Integrate `RateLimiter` service into `/v1/chat/completions`, emitting `X-RateLimit-Remaining-Requests`, `X-RateLimit-Remaining-Tokens`, and `Retry-After` on `429`.
  - Enforce fail-closed (`503`) if Redis raises a connection/timeout error.
- **TDD Acceptance Criteria**:
  - Bursting RPM above limit returns `429` with `Retry-After` and does **not** drain TPM on rejected requests.
  - Sending a single request exceeding TPM returns `429` and does **not** consume an RPM slot.
  - Under 20 concurrent async requests with `rpm_limit=5`, exactly 5 succeed and 15 get `429`.
  - Stopping/mocking Redis failure returns `503` (`gateway_state_unavailable`).
- **Verification Command**:
  ```bash
  pytest tests/integration/test_rate_limiter.py -v
  ```

### Step 4: Atomic Budget Reservation & Reconciliation via Redis Lua
- **Scope**:
  - Write `lua/reserve_budget.lua` and `lua/reconcile_budget.lua` using integer micro-dollars (`micro_usd`) and per-request reservation keys with TTL.
  - Implement `PricingCatalog` (per-model input/output cost per 1M tokens) and `BudgetManager` service.
  - Wire pre-call reservation → upstream call → `try/finally` reconciliation (refunding full reservation if upstream fails, or settling actual cost and returning `X-Budget-Remaining`).
  - Ensure fail-closed (`503`) if Redis is unavailable during reservation.
- **TDD Acceptance Criteria**:
  - 25 concurrent requests racing on a team with budget for only 3 requests result in **at most 3** allowed and 0 negative-balance overspend.
  - When upstream returns fewer completion tokens than `max_tokens`, the unused reserved difference is immediately refunded and reflected in `X-Budget-Remaining`.
  - When upstream fails (`500`/timeout), 100% of the reserved budget is refunded.
  - Reconciling the same `request_id` twice is idempotent (no double charge or double refund).
- **Verification Command**:
  ```bash
  pytest tests/integration/test_budget_control.py -v
  ```

### Step 5: Capability-Aware Fallback Router & Per-Provider Circuit Breaker
- **Scope**:
  - Implement `CircuitBreaker` (`CLOSED`, `OPEN`, `HALF_OPEN`) per provider with configurable failure threshold and cooldown window.
  - Implement `CapabilityMatrix` and `FallbackRouter` that evaluates ordered provider routes, filters by required request capabilities (`tools`, `json_schema`, `max_context_tokens`), skips `OPEN` circuits, and fails over on `RetryableProviderError`.
  - Set response headers `X-Provider-Used`, `X-Model-Used`, and `X-Fallback-Triggered`.
  - Ensure `NonRetryableProviderError` (`400`/`422`) does **not** trigger fallback or trip the circuit breaker.
- **TDD Acceptance Criteria**:
  - Primary `openai-mock` returns `429` / `500` / timeout → router transparently falls back to `anthropic-mock` (or `ollama`) with `X-Fallback-Triggered: true` and `X-Provider-Used: anthropic-mock`.
  - After $N$ consecutive primary failures, circuit opens and subsequent requests skip primary immediately without waiting for timeout; after cooldown, `HALF_OPEN` probe closes circuit on success.
  - Request with `tools` fails over only to tool-capable providers; if only non-tool provider (e.g., basic Ollama model without tool support) remains, router returns `503` (`no_capable_fallback`) instead of dropping tools.
  - Primary returning `400` propagates `400` without fallback and keeps circuit `CLOSED`.
- **Verification Command**:
  ```bash
  pytest tests/integration/test_fallback_and_circuit_breaker.py -v
  ```

### Step 6: OpenTelemetry, Prometheus, Grafana & Docker Compose Stack
- **Scope**:
  - Instrument FastAPI + `httpx` + custom spans (`auth`, `rate_limit`, `budget_reserve`, `provider_attempt`, `budget_reconcile`) using OpenTelemetry SDK (console/OTLP exporter configurable via env).
  - Expose Prometheus metrics on `/metrics`:
    - `gateway_requests_total{team,provider,status,fallback}`
    - `gateway_request_duration_seconds{provider}`
    - `gateway_tokens_total{team,provider,type}`
    - `gateway_spend_micro_usd_total{team,provider}`
    - `gateway_rate_limit_rejections_total{team,bucket}`
    - `gateway_circuit_breaker_state{provider}` (`0=closed, 1=open, 2=half_open`)
    - `gateway_redis_errors_total{operation}`
  - Add `Dockerfile`, `docker-compose.yml` (gateway, redis, openai-mock, anthropic-mock, prometheus, grafana, optional ollama profile), Prometheus scrape config, and pre-provisioned Grafana dashboard JSON.
  - Write end-to-end tests verifying headers, `/metrics` counters, and full failover + budget flow.
- **TDD Acceptance Criteria**:
  - `GET /metrics` returns `200` and contains populated counters/histograms after test traffic (including fallback and rate-limit rejection counters).
  - OpenTelemetry in-memory span exporter captures parent request span + child spans (`rate_limit`, `budget_reserve`, `provider_attempt`, `budget_reconcile`) with attributes (`provider`, `fallback_triggered`, `team_id`).
  - `docker compose config` validates cleanly and all services start healthy.
- **Verification Command**:
  ```bash
  pytest tests/e2e/test_observability_and_e2e.py -v
  pytest -v
  docker compose config
  ```

---

## 5. Target Repository Structure

```text
llm-gateway-lite/
├── PLAN.md
├── README.md
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── config/
│   └── gateway.yaml                  # Teams, limits, pricing, routes & capability matrix
├── src/
│   └── llm_gateway/
│       ├── __init__.py
│       ├── main.py                   # FastAPI app, middleware, routes (/v1/chat/completions, /health, /ready, /metrics)
│       ├── config.py                 # Pydantic settings & YAML loader
│       ├── auth.py                   # Bearer team key verification
│       ├── schemas.py                # OpenAI-compatible request/response/error models
│       ├── redis_client.py           # Async Redis client, Lua script loader, fail-closed wrapper
│       ├── rate_limiter.py           # Dual-bucket RPM + TPM service
│       ├── budget.py                 # Atomic micro-USD reservation & reconciliation service
│       ├── circuit_breaker.py        # Per-provider CLOSED/OPEN/HALF_OPEN state machine
│       ├── router.py                 # Capability-aware fallback router
│       ├── telemetry.py              # OpenTelemetry tracer setup & Prometheus metrics registry
│       ├── lua/
│       │   ├── rate_limit_dual.lua
│       │   ├── reserve_budget.lua
│       │   └── reconcile_budget.lua
│       └── providers/
│           ├── __init__.py
│           ├── base.py               # Abstract LLMProvider & error taxonomy
│           ├── openai_compat.py      # OpenAI-compatible adapter
│           ├── anthropic_compat.py   # Anthropic-compatible adapter (OpenAI <-> Anthropic translation)
│           └── ollama.py             # Local Ollama adapter
├── mocks/
│   ├── __init__.py
│   ├── openai_mock.py                # Local FastAPI OpenAI mock (supports fault injection)
│   └── anthropic_mock.py             # Local FastAPI Anthropic mock (supports fault injection)
├── observability/
│   ├── prometheus.yml                # Prometheus scrape config targeting gateway:8000/metrics
│   └── grafana/
│       ├── provisioning/
│       │   ├── datasources/
│       │   │   └── prometheus.yml
│       │   └── dashboards/
│       │       └── dashboards.yml
│       └── dashboards/
│           └── llm_gateway_overview.json
└── tests/
    ├── conftest.py                   # Shared fixtures (Redis flush, mock servers, TestClient/AsyncClient)
    ├── unit/
    │   ├── test_auth_and_schemas.py
    │   └── test_providers.py
    ├── integration/
    │   ├── test_rate_limiter.py
    │   ├── test_budget_control.py
    │   ├── test_fallback_and_circuit_breaker.py
    │   └── test_ollama_live.py       # Marked @pytest.mark.ollama
    └── e2e/
        └── test_observability_and_e2e.py
```
