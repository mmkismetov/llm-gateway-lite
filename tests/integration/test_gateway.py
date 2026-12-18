"""Integration tests for the FastAPI LLM Gateway."""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
import pytest_asyncio
from redis.asyncio import Redis

from app.main import create_app
from app.models import TeamConfig
from app.providers.adapters import MockAnthropicProvider, MockOpenAIProvider

try:
    import lupa  # noqa: F401
    import fakeredis.aioredis as fakeredis_async

    HAS_FAKEREDIS_LUA = True
except ImportError:
    HAS_FAKEREDIS_LUA = False


@pytest_asyncio.fixture
async def redis_client():
    """Provide an async Redis client capable of executing Lua scripts."""
    if HAS_FAKEREDIS_LUA:
        client = fakeredis_async.FakeRedis(decode_responses=False)
        yield client
        await client.aclose()
        return

    client = Redis(host="localhost", port=6379, db=15, socket_connect_timeout=1.0)
    await client.ping()
    yield client
    await client.flushdb()
    await client.aclose()


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


def _chat_payload(*, model: str = "gpt-4o-mini", text: str = "Hello!", max_tokens: int = 128) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
    }


@pytest.mark.asyncio
async def test_health_and_auth_failures(redis_client: Redis) -> None:
    """Health reports Redis ok; missing or invalid Bearer tokens return 401."""
    app = create_app(
        redis_client=redis_client,
        key_prefix=f"gw:{uuid.uuid4().hex[:8]}",
        providers=[MockOpenAIProvider(), MockAnthropicProvider()],
    )

    async with _make_client(app) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["redis"] == "connected"

        # Missing Authorization header
        r_missing = await client.post("/v1/chat/completions", json=_chat_payload())
        assert r_missing.status_code == 401
        assert r_missing.json()["error"]["code"] == "invalid_api_key"
        assert "X-Request-Id" in r_missing.headers

        # Invalid Bearer key
        r_invalid = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(),
            headers={"Authorization": "Bearer sk-wrong-key"},
        )
        assert r_invalid.status_code == 401
        assert r_invalid.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_rpm_and_tpm_rate_limit_rejections(redis_client: Redis) -> None:
    """RPM exhaustion and TPM exhaustion return 429 with Retry-After."""
    teams = [
        TeamConfig(
            team_id="team-rpm",
            api_key="sk-rpm",
            rpm_limit=1,
            tpm_limit=100_000,
            monthly_budget_usd=10.0,
        ),
        TeamConfig(
            team_id="team-tpm",
            api_key="sk-tpm",
            rpm_limit=10,
            tpm_limit=50,
            monthly_budget_usd=10.0,
        ),
    ]
    app = create_app(
        redis_client=redis_client,
        teams=teams,
        key_prefix=f"gw:{uuid.uuid4().hex[:8]}",
        providers=[MockOpenAIProvider()],
    )

    async with _make_client(app) as client:
        # RPM limit = 1 -> 1st passes, 2nd returns 429 with Retry-After
        r1 = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(max_tokens=16),
            headers={"Authorization": "Bearer sk-rpm"},
        )
        r2 = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(max_tokens=16),
            headers={"Authorization": "Bearer sk-rpm"},
        )
        assert r1.status_code == 200
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "rate_limit_exceeded"
        assert int(r2.headers["Retry-After"]) >= 1

        # TPM limit = 50 -> request with max_tokens=200 exceeds TPM immediately
        r_tpm = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(max_tokens=200),
            headers={"Authorization": "Bearer sk-tpm"},
        )
        assert r_tpm.status_code == 429
        assert "tpm" in r_tpm.json()["error"]["message"]
        assert int(r_tpm.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_concurrent_budget_race_rejection(redis_client: Redis) -> None:
    """Concurrent requests racing near a tight budget cap never overspend."""
    # gpt-4o output pricing = $10/1M => max_tokens=50_000 reserves ~$0.50 per request.
    # With a $0.75 budget and artificial 50ms latency, only 1 concurrent request can reserve.
    teams = [
        TeamConfig(
            team_id="team-race",
            api_key="sk-race",
            rpm_limit=100,
            tpm_limit=1_000_000,
            monthly_budget_usd=0.75,
        )
    ]
    app = create_app(
        redis_client=redis_client,
        teams=teams,
        key_prefix=f"gw:{uuid.uuid4().hex[:8]}",
        providers=[MockOpenAIProvider(default_model="gpt-4o", latency_ms=50.0)],
    )

    async with _make_client(app) as client:
        responses = await asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions",
                    json=_chat_payload(model="gpt-4o", max_tokens=50_000),
                    headers={"Authorization": "Bearer sk-race"},
                )
                for _ in range(5)
            ]
        )

    ok_responses = [r for r in responses if r.status_code == 200]
    rejected_responses = [r for r in responses if r.status_code == 429]

    assert len(ok_responses) == 1
    assert len(rejected_responses) == 4
    assert all(r.json()["error"]["code"] == "budget_exceeded" for r in rejected_responses)

    status = await app.state.budget_ledger.get_status(
        team_id="team-race", budget_limit_usd=0.75
    )
    assert status.reserved_usd == 0.0
    assert status.spent_usd <= 0.75


@pytest.mark.asyncio
async def test_primary_failure_triggers_fallback_headers_and_metrics(redis_client: Redis) -> None:
    """Primary 500 fails over to secondary, sets routing headers, and increments /metrics."""
    teams = [
        TeamConfig(
            team_id="team-fb",
            api_key="sk-fb",
            rpm_limit=60,
            tpm_limit=100_000,
            monthly_budget_usd=10.0,
        )
    ]
    primary = MockOpenAIProvider(fail_mode="500")
    secondary = MockAnthropicProvider()
    app = create_app(
        redis_client=redis_client,
        teams=teams,
        key_prefix=f"gw:{uuid.uuid4().hex[:8]}",
        providers=[primary, secondary],
    )

    async with _make_client(app) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(max_tokens=100),
            headers={"Authorization": "Bearer sk-fb"},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Provider-Used"] == "anthropic-mock"
        assert resp.headers["X-Fallback-Triggered"] == "true"
        assert float(resp.headers["X-Budget-Remaining"]) <= 10.0
        assert "X-Request-Id" in resp.headers

        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert "gateway_requests_total" in text
        assert "gateway_tokens_total" in text
        assert "gateway_budget_reserved_usd" in text
        assert "gateway_fallback_total" in text
        assert "gateway_circuit_breaker_state" in text
        assert "gateway_request_duration_seconds" in text
        assert 'team="team-fb",provider="anthropic-mock"' in text or (
            'provider="anthropic-mock"' in text and 'team="team-fb"' in text
        )


@pytest.mark.asyncio
async def test_commit_vs_rollback_budget_reconciliation(redis_client: Redis) -> None:
    """Success commits lower actual cost; total upstream failure rolls back full reservation."""
    teams = [
        TeamConfig(
            team_id="team-reconcile",
            api_key="sk-reconcile",
            rpm_limit=60,
            tpm_limit=1_000_000,
            monthly_budget_usd=5.00,
        )
    ]
    primary = MockOpenAIProvider(default_model="gpt-4o", fail_mode="500")
    app = create_app(
        redis_client=redis_client,
        teams=teams,
        key_prefix=f"gw:{uuid.uuid4().hex[:8]}",
        providers=[primary],
    )

    async with _make_client(app) as client:
        # 1. Upstream failure -> 503 and full budget rollback (spent=0, reserved=0)
        fail_resp = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(model="gpt-4o", max_tokens=50_000),
            headers={"Authorization": "Bearer sk-reconcile"},
        )
        assert fail_resp.status_code == 503

        after_fail = await app.state.budget_ledger.get_status(
            team_id="team-reconcile", budget_limit_usd=5.00
        )
        assert after_fail.spent_usd == pytest.approx(0.0)
        assert after_fail.reserved_usd == pytest.approx(0.0)
        assert after_fail.remaining_usd == pytest.approx(5.00)

        # 2. Recover provider -> commit actual tiny cost (far below reserved $0.50)
        primary.fail_mode = "none"
        ok_resp = await client.post(
            "/v1/chat/completions",
            json=_chat_payload(model="gpt-4o", max_tokens=50_000),
            headers={"Authorization": "Bearer sk-reconcile"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.headers["X-Fallback-Triggered"] == "false"

        after_ok = await app.state.budget_ledger.get_status(
            team_id="team-reconcile", budget_limit_usd=5.00
        )
        assert after_ok.reserved_usd == pytest.approx(0.0)
        assert 0.0 < after_ok.spent_usd < 0.01  # Actual cost << $0.50 worst-case reservation
        assert float(ok_resp.headers["X-Budget-Remaining"]) == pytest.approx(
            after_ok.remaining_usd, abs=1e-6
        )
