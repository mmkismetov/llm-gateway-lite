"""Unit tests for atomic dual-bucket (RPM + TPM) Redis Lua rate limiter."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.config import Settings
from app.limiter.rate_limiter import DualBucketRateLimiter
from app.models import ChatCompletionRequest, ChatMessage, TeamConfig

try:
    import lupa  # noqa: F401
    import fakeredis.aioredis as fakeredis_async

    HAS_FAKEREDIS_LUA = True
except ImportError:
    HAS_FAKEREDIS_LUA = False


@pytest_asyncio.fixture
async def redis_client():
    """Provide an async Redis client capable of executing Lua scripts.

    Uses fakeredis when lupa is available, otherwise connects to local Redis db=15.
    """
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


@pytest.fixture
def key_prefix() -> str:
    return f"test:rl:{uuid.uuid4().hex[:8]}"


@pytest.mark.asyncio
async def test_normal_pass_within_rpm_and_tpm_limits(redis_client: Redis, key_prefix: str) -> None:
    """Requests within both RPM and TPM limits succeed and decrement both buckets."""
    limiter = DualBucketRateLimiter(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    result = await limiter.check_and_consume(
        team_id="team-alpha",
        rpm_limit=10,
        tpm_limit=1_000,
        estimated_tokens=250,
        now=t0,
    )

    assert result.allowed is True
    assert result.reason == "ok"
    assert result.remaining_rpm == pytest.approx(9.0)
    assert result.remaining_tpm == pytest.approx(750.0)
    assert result.retry_after_seconds == 0.0


@pytest.mark.asyncio
async def test_rpm_exhaustion_blocks_with_retry_after(redis_client: Redis, key_prefix: str) -> None:
    """Exhausting the RPM bucket rejects further requests with an accurate retry_after."""
    limiter = DualBucketRateLimiter(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    # RPM limit = 2 (refill rate = 2/60 req/s => 30s per request)
    r1 = await limiter.check_and_consume(
        team_id="team-rpm",
        rpm_limit=2,
        tpm_limit=10_000,
        estimated_tokens=100,
        now=t0,
    )
    r2 = await limiter.check_and_consume(
        team_id="team-rpm",
        rpm_limit=2,
        tpm_limit=10_000,
        estimated_tokens=100,
        now=t0,
    )
    r3 = await limiter.check_and_consume(
        team_id="team-rpm",
        rpm_limit=2,
        tpm_limit=10_000,
        estimated_tokens=100,
        now=t0,
    )

    assert r1.allowed is True
    assert r2.allowed is True
    assert r3.allowed is False
    assert r3.reason == "rpm"
    assert r3.remaining_rpm == pytest.approx(0.0)
    assert r3.remaining_tpm == pytest.approx(9_800.0)
    assert r3.retry_after_seconds == pytest.approx(30.0, rel=1e-3)


@pytest.mark.asyncio
async def test_tpm_exhaustion_does_not_leak_rpm_token(redis_client: Redis, key_prefix: str) -> None:
    """A large-token request rejected by TPM must NOT consume an RPM token (atomicity)."""
    limiter = DualBucketRateLimiter(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    # First small request initializes bucket: rpm 2 -> 1, tpm 1000 -> 900
    first = await limiter.check_and_consume(
        team_id="team-atomic",
        rpm_limit=2,
        tpm_limit=1_000,
        estimated_tokens=100,
        now=t0,
    )
    assert first.allowed is True
    assert first.remaining_rpm == pytest.approx(1.0)
    assert first.remaining_tpm == pytest.approx(900.0)

    # Large prompt exceeds remaining TPM (950 > 900), even though RPM has 1 slot left
    rejected = await limiter.check_and_consume(
        team_id="team-atomic",
        rpm_limit=2,
        tpm_limit=1_000,
        estimated_tokens=950,
        now=t0,
    )
    assert rejected.allowed is False
    assert rejected.reason == "tpm"
    assert rejected.remaining_rpm == pytest.approx(1.0)
    assert rejected.remaining_tpm == pytest.approx(900.0)
    assert rejected.retry_after_seconds > 0.0

    # Subsequent small request must still succeed because the RPM token was NOT leaked
    followup = await limiter.check_and_consume(
        team_id="team-atomic",
        rpm_limit=2,
        tpm_limit=1_000,
        estimated_tokens=200,
        now=t0,
    )
    assert followup.allowed is True
    assert followup.remaining_rpm == pytest.approx(0.0)
    assert followup.remaining_tpm == pytest.approx(700.0)


@pytest.mark.asyncio
async def test_token_refill_over_elapsed_time(redis_client: Redis, key_prefix: str) -> None:
    """Both RPM and TPM buckets refill proportionally as time advances."""
    limiter = DualBucketRateLimiter(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    # Consume entire RPM (1) and TPM (600) capacity
    first = await limiter.check_and_consume(
        team_id="team-refill",
        rpm_limit=1,
        tpm_limit=600,
        estimated_tokens=600,
        now=t0,
    )
    assert first.allowed is True

    # Halfway through the minute (30s): rpm=0.5 (<1), tpm=300 -> still rejected
    mid = await limiter.check_and_consume(
        team_id="team-refill",
        rpm_limit=1,
        tpm_limit=600,
        estimated_tokens=200,
        now=t0 + 30.0,
    )
    assert mid.allowed is False
    assert mid.reason == "rpm"
    assert mid.remaining_rpm == pytest.approx(0.5)
    assert mid.remaining_tpm == pytest.approx(300.0)
    assert mid.retry_after_seconds == pytest.approx(30.0, rel=1e-3)

    # At t0 + 60s: both buckets fully refilled (capped at capacity) -> allowed
    refilled = await limiter.check_and_consume(
        team_id="team-refill",
        rpm_limit=1,
        tpm_limit=600,
        estimated_tokens=500,
        now=t0 + 60.0,
    )
    assert refilled.allowed is True
    assert refilled.remaining_rpm == pytest.approx(0.0)
    assert refilled.remaining_tpm == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_redis_connection_error_triggers_fail_closed() -> None:
    """When Redis raises a connection error, fail-closed mode rejects the request."""
    broken_redis = AsyncMock(spec=Redis)
    failing_script = AsyncMock(side_effect=RedisConnectionError("Redis connection refused"))
    broken_redis.register_script.return_value = failing_script

    limiter = DualBucketRateLimiter(broken_redis, fail_closed=True)
    result = await limiter.check_and_consume(
        team_id="team-down",
        rpm_limit=60,
        tpm_limit=100_000,
        estimated_tokens=100,
    )

    assert result.allowed is False
    assert result.reason == "redis_unavailable"
    assert result.remaining_rpm == 0.0
    assert result.remaining_tpm == 0.0
    assert result.retry_after_seconds > 0.0


def test_settings_and_models_defaults() -> None:
    """Verify Settings defaults and OpenAI/TeamConfig model validation."""
    settings = Settings(_env_file=None)
    assert settings.FAIL_CLOSED_ON_REDIS_ERROR is True
    assert settings.DEFAULT_RPM_LIMIT == 60
    assert settings.DEFAULT_TPM_LIMIT == 100_000

    team = TeamConfig(
        team_id="team-eng",
        api_key="sk-team-eng-secret",
        rpm_limit=60,
        tpm_limit=100_000,
        monthly_budget_usd=50.0,
        allowed_models=["gpt-4o-mini", "qwen2.5:0.5b"],
        require_tools=False,
    )
    req = ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[ChatMessage(role="user", content="hello")],
        max_tokens=128,
    )
    assert team.team_id == "team-eng"
    assert req.stream is False
