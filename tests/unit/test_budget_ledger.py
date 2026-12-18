"""Unit tests for pricing estimator and atomic Redis Lua budget ledger."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.budget.ledger import BudgetLedger, BudgetUnavailableError
from app.budget.pricing import (
    ModelPricing,
    calculate_cost_usd,
    estimate_max_cost_usd,
)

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


@pytest.fixture
def key_prefix() -> str:
    return f"test:budget:{uuid.uuid4().hex[:8]}"


@pytest.mark.asyncio
async def test_reserve_then_commit_lower_actual_refunds_difference(
    redis_client: Redis, key_prefix: str
) -> None:
    """Normal flow: reserve worst-case cost, then commit smaller actual cost."""
    ledger = BudgetLedger(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    res = await ledger.reserve(
        team_id="team-a",
        request_id="req-1",
        estimated_cost_usd=0.40,
        budget_limit_usd=1.00,
        now=t0,
    )
    assert res.allowed is True
    assert res.reason == "reserved"
    assert res.spent_usd == pytest.approx(0.0)
    assert res.reserved_usd == pytest.approx(0.40)
    assert res.remaining_usd == pytest.approx(0.60)

    commit = await ledger.commit(
        team_id="team-a",
        request_id="req-1",
        actual_cost_usd=0.15,
    )
    assert commit.settled is True
    assert commit.reason == "committed"
    assert commit.spent_usd == pytest.approx(0.15)
    assert commit.reserved_usd == pytest.approx(0.0)

    status = await ledger.get_status(team_id="team-a", budget_limit_usd=1.00, now=t0)
    assert status.spent_usd == pytest.approx(0.15)
    assert status.reserved_usd == pytest.approx(0.0)
    assert status.remaining_usd == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_reserve_then_rollback_restores_full_budget(
    redis_client: Redis, key_prefix: str
) -> None:
    """Upstream failure: rollback releases the full reservation without charging spent."""
    ledger = BudgetLedger(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    res = await ledger.reserve(
        team_id="team-b",
        request_id="req-fail",
        estimated_cost_usd=0.75,
        budget_limit_usd=1.00,
        now=t0,
    )
    assert res.allowed is True
    assert res.remaining_usd == pytest.approx(0.25)

    rb = await ledger.rollback(team_id="team-b", request_id="req-fail")
    assert rb.settled is True
    assert rb.reason == "rolled_back"
    assert rb.spent_usd == pytest.approx(0.0)
    assert rb.reserved_usd == pytest.approx(0.0)

    status = await ledger.get_status(team_id="team-b", budget_limit_usd=1.00, now=t0)
    assert status.spent_usd == pytest.approx(0.0)
    assert status.reserved_usd == pytest.approx(0.0)
    assert status.remaining_usd == pytest.approx(1.00)


@pytest.mark.asyncio
async def test_sequential_and_concurrent_race_near_budget_cap(
    redis_client: Redis, key_prefix: str
) -> None:
    """Near budget cap ($1.00), only one $0.60 request can reserve; others are rejected."""
    ledger = BudgetLedger(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    # Sequential check
    r1 = await ledger.reserve(
        team_id="team-seq",
        request_id="seq-1",
        estimated_cost_usd=0.60,
        budget_limit_usd=1.00,
        now=t0,
    )
    r2 = await ledger.reserve(
        team_id="team-seq",
        request_id="seq-2",
        estimated_cost_usd=0.60,
        budget_limit_usd=1.00,
        now=t0,
    )
    assert r1.allowed is True
    assert r2.allowed is False
    assert r2.reason == "budget_exceeded"
    assert r2.remaining_usd == pytest.approx(0.40)

    # Concurrent race: 10 simultaneous $0.60 requests against a $1.00 cap
    results = await asyncio.gather(
        *[
            ledger.reserve(
                team_id="team-race",
                request_id=f"race-{i}",
                estimated_cost_usd=0.60,
                budget_limit_usd=1.00,
                now=t0,
            )
            for i in range(10)
        ]
    )
    allowed = [r for r in results if r.allowed]
    rejected = [r for r in results if not r.allowed]

    assert len(allowed) == 1
    assert len(rejected) == 9
    assert all(r.reason == "budget_exceeded" for r in rejected)

    status = await ledger.get_status(team_id="team-race", budget_limit_usd=1.00, now=t0)
    assert status.spent_usd + status.reserved_usd <= 1.00
    assert status.reserved_usd == pytest.approx(0.60)
    assert status.remaining_usd == pytest.approx(0.40)


@pytest.mark.asyncio
async def test_idempotent_commit_and_rollback(redis_client: Redis, key_prefix: str) -> None:
    """Calling commit or rollback twice for the same request_id is a safe no-op."""
    ledger = BudgetLedger(redis_client, key_prefix=key_prefix)
    t0 = 1_700_000_000.0

    # Idempotent commit
    await ledger.reserve(
        team_id="team-idem",
        request_id="req-commit",
        estimated_cost_usd=0.50,
        budget_limit_usd=2.00,
        now=t0,
    )
    c1 = await ledger.commit(team_id="team-idem", request_id="req-commit", actual_cost_usd=0.20)
    c2 = await ledger.commit(team_id="team-idem", request_id="req-commit", actual_cost_usd=0.20)
    assert c1.settled is True
    assert c2.settled is False
    assert c2.reason == "already_settled"
    assert c2.spent_usd == pytest.approx(0.20)
    assert c2.reserved_usd == pytest.approx(0.0)

    # Idempotent rollback
    await ledger.reserve(
        team_id="team-idem",
        request_id="req-rb",
        estimated_cost_usd=0.50,
        budget_limit_usd=2.00,
        now=t0,
    )
    rb1 = await ledger.rollback(team_id="team-idem", request_id="req-rb")
    rb2 = await ledger.rollback(team_id="team-idem", request_id="req-rb")
    assert rb1.settled is True
    assert rb2.settled is False
    assert rb2.reason == "already_settled"
    assert rb2.spent_usd == pytest.approx(0.20)
    assert rb2.reserved_usd == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_expired_reservation_is_reclaimed_after_ttl(
    redis_client: Redis, key_prefix: str
) -> None:
    """Crashed requests whose reservations pass TTL do not permanently lock funds."""
    ledger = BudgetLedger(redis_client, key_prefix=key_prefix, reservation_ttl_seconds=300)
    t0 = 1_700_000_000.0

    first = await ledger.reserve(
        team_id="team-ttl",
        request_id="req-crashed",
        estimated_cost_usd=0.90,
        budget_limit_usd=1.00,
        now=t0,
    )
    assert first.allowed is True

    # Before TTL expires, another $0.50 request is rejected
    mid = await ledger.reserve(
        team_id="team-ttl",
        request_id="req-mid",
        estimated_cost_usd=0.50,
        budget_limit_usd=1.00,
        now=t0 + 100.0,
    )
    assert mid.allowed is False

    # After TTL (301s), the abandoned reservation is swept and new reservation succeeds
    after = await ledger.reserve(
        team_id="team-ttl",
        request_id="req-after",
        estimated_cost_usd=0.50,
        budget_limit_usd=1.00,
        now=t0 + 301.0,
    )
    assert after.allowed is True
    assert after.reserved_usd == pytest.approx(0.50)
    assert after.remaining_usd == pytest.approx(0.50)


@pytest.mark.asyncio
async def test_redis_error_triggers_fail_closed() -> None:
    """Redis connection errors reject reservations (fail-closed) and raise on status."""
    broken_redis = AsyncMock(spec=Redis)
    failing_script = AsyncMock(side_effect=RedisConnectionError("Redis unavailable"))
    broken_redis.register_script.return_value = failing_script

    ledger = BudgetLedger(broken_redis, fail_closed=True)
    res = await ledger.reserve(
        team_id="team-down",
        request_id="req-down",
        estimated_cost_usd=0.10,
        budget_limit_usd=10.00,
    )
    assert res.allowed is False
    assert res.reason == "redis_unavailable"

    with pytest.raises(BudgetUnavailableError):
        await ledger.get_status(team_id="team-down", budget_limit_usd=10.00)


def test_pricing_table_and_worst_case_estimator() -> None:
    """Verify pricing calculations for OpenAI-mock, Anthropic-mock, and Ollama."""
    # OpenAI-mock: 0.15/1M input, 0.60/1M output
    openai_est = estimate_max_cost_usd("gpt-4o-mini", prompt_tokens=1_000, max_tokens=500)
    assert openai_est == pytest.approx(0.00045)

    # Anthropic-mock: 0.80/1M input, 4.00/1M output
    anthropic_actual = calculate_cost_usd(
        "claude-3-5-haiku", prompt_tokens=1_000, completion_tokens=200
    )
    assert anthropic_actual == pytest.approx(0.0016)

    # Local Ollama defaults to $0.00, but supports custom virtual rates
    assert estimate_max_cost_usd("qwen2.5:0.5b", prompt_tokens=2_000, max_tokens=512) == 0.0
    virtual_table = {"qwen2.5:0.5b": ModelPricing(input_per_1m_usd=0.05, output_per_1m_usd=0.10)}
    virtual_est = estimate_max_cost_usd(
        "qwen2.5:0.5b", prompt_tokens=1_000_000, max_tokens=1_000_000, pricing_table=virtual_table
    )
    assert virtual_est == pytest.approx(0.15)
