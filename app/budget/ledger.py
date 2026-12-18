"""Atomic per-team budget reservation, commit, and rollback backed by Redis Lua."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

MICRO_USD_SCALE = 1_000_000


def _usd_to_micro(amount_usd: float) -> int:
    if amount_usd < 0:
        raise ValueError("USD amount must be non-negative")
    return int(round(amount_usd * MICRO_USD_SCALE))


def _micro_to_usd(amount_micro: int) -> float:
    return round(amount_micro / MICRO_USD_SCALE, 6)


# Shared Lua helper snippet to sweep expired reservations so crashed requests
# never permanently lock team funds.
_SWEEP_EXPIRED_LUA = """
local function sweep_expired(reserved_key, res_amounts_key, res_exp_key, now)
    local reserved = tonumber(redis.call("GET", reserved_key) or "0")
    local expired = redis.call("ZRANGEBYSCORE", res_exp_key, "-inf", now)
    if #expired > 0 then
        for _, req_id in ipairs(expired) do
            local amt = tonumber(redis.call("HGET", res_amounts_key, req_id) or "0")
            redis.call("HDEL", res_amounts_key, req_id)
            redis.call("ZREM", res_exp_key, req_id)
            reserved = reserved - amt
        end
        if reserved < 0 then
            reserved = 0
        end
        redis.call("SET", reserved_key, tostring(reserved))
    end
    return reserved
end
"""

# KEYS: [spent_key, reserved_key, res_amounts_key, res_exp_key]
# ARGV: [request_id, estimated_micro, budget_limit_micro, now, ttl_seconds]
# Returns: {allowed (1|0), reason, spent_micro, reserved_micro, remaining_micro}
RESERVE_BUDGET_LUA = (
    _SWEEP_EXPIRED_LUA
    + """
local spent_key = KEYS[1]
local reserved_key = KEYS[2]
local res_amounts_key = KEYS[3]
local res_exp_key = KEYS[4]

local request_id = ARGV[1]
local estimated = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local ttl_seconds = tonumber(ARGV[5])

local spent = tonumber(redis.call("GET", spent_key) or "0")
local reserved = sweep_expired(reserved_key, res_amounts_key, res_exp_key, now)

-- Idempotent check: if this request_id already holds a reservation, return ok.
local existing = redis.call("HGET", res_amounts_key, request_id)
if existing then
    local remaining = math.max(0, limit - spent - reserved)
    return {1, "already_reserved", tostring(spent), tostring(reserved), tostring(remaining)}
end

if spent + reserved + estimated > limit then
    local remaining = math.max(0, limit - spent - reserved)
    return {0, "budget_exceeded", tostring(spent), tostring(reserved), tostring(remaining)}
end

reserved = reserved + estimated
redis.call("HSET", res_amounts_key, request_id, tostring(estimated))
redis.call("ZADD", res_exp_key, now + ttl_seconds, request_id)
redis.call("SET", reserved_key, tostring(reserved))

local remaining = math.max(0, limit - spent - reserved)
return {1, "reserved", tostring(spent), tostring(reserved), tostring(remaining)}
"""
)

# KEYS: [spent_key, reserved_key, res_amounts_key, res_exp_key]
# ARGV: [request_id, actual_micro]
# Returns: {settled (1|0), reason, spent_micro, reserved_micro}
COMMIT_BUDGET_LUA = """
local spent_key = KEYS[1]
local reserved_key = KEYS[2]
local res_amounts_key = KEYS[3]
local res_exp_key = KEYS[4]

local request_id = ARGV[1]
local actual = tonumber(ARGV[2])

local spent = tonumber(redis.call("GET", spent_key) or "0")
local reserved = tonumber(redis.call("GET", reserved_key) or "0")

local res_amt = redis.call("HGET", res_amounts_key, request_id)
if not res_amt then
    return {0, "already_settled", tostring(spent), tostring(reserved)}
end

redis.call("HDEL", res_amounts_key, request_id)
redis.call("ZREM", res_exp_key, request_id)

reserved = reserved - tonumber(res_amt)
if reserved < 0 then
    reserved = 0
end
spent = spent + actual

redis.call("SET", spent_key, tostring(spent))
redis.call("SET", reserved_key, tostring(reserved))

return {1, "committed", tostring(spent), tostring(reserved)}
"""

# KEYS: [spent_key, reserved_key, res_amounts_key, res_exp_key]
# ARGV: [request_id]
# Returns: {settled (1|0), reason, spent_micro, reserved_micro}
ROLLBACK_BUDGET_LUA = """
local spent_key = KEYS[1]
local reserved_key = KEYS[2]
local res_amounts_key = KEYS[3]
local res_exp_key = KEYS[4]

local request_id = ARGV[1]

local spent = tonumber(redis.call("GET", spent_key) or "0")
local reserved = tonumber(redis.call("GET", reserved_key) or "0")

local res_amt = redis.call("HGET", res_amounts_key, request_id)
if not res_amt then
    return {0, "already_settled", tostring(spent), tostring(reserved)}
end

redis.call("HDEL", res_amounts_key, request_id)
redis.call("ZREM", res_exp_key, request_id)

reserved = reserved - tonumber(res_amt)
if reserved < 0 then
    reserved = 0
end

redis.call("SET", reserved_key, tostring(reserved))
return {1, "rolled_back", tostring(spent), tostring(reserved)}
"""

# KEYS: [spent_key, reserved_key, res_amounts_key, res_exp_key]
# ARGV: [now]
# Returns: {spent_micro, reserved_micro}
STATUS_BUDGET_LUA = (
    _SWEEP_EXPIRED_LUA
    + """
local spent_key = KEYS[1]
local reserved_key = KEYS[2]
local res_amounts_key = KEYS[3]
local res_exp_key = KEYS[4]
local now = tonumber(ARGV[1])

local spent = tonumber(redis.call("GET", spent_key) or "0")
local reserved = sweep_expired(reserved_key, res_amounts_key, res_exp_key, now)
return {tostring(spent), tostring(reserved)}
"""
)


class BudgetUnavailableError(RuntimeError):
    """Raised when Redis is unreachable and budget state cannot be safely accessed."""


@dataclass(frozen=True, slots=True)
class ReservationResult:
    """Outcome of a pre-request atomic budget reservation."""

    allowed: bool
    reason: str
    spent_usd: float
    reserved_usd: float
    remaining_usd: float


@dataclass(frozen=True, slots=True)
class SettlementResult:
    """Outcome of an atomic budget commit or rollback."""

    settled: bool
    reason: str
    spent_usd: float
    reserved_usd: float


@dataclass(frozen=True, slots=True)
class BudgetStatus:
    """Current budget breakdown for a team."""

    spent_usd: float
    reserved_usd: float
    remaining_usd: float


class BudgetLedger:
    """Redis Lua atomic budget ledger supporting reserve, commit, rollback, and status."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        fail_closed: bool = True,
        key_prefix: str = "budget",
        reservation_ttl_seconds: int = 300,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis_client
        self._fail_closed = fail_closed
        self._key_prefix = key_prefix
        self._reservation_ttl_seconds = reservation_ttl_seconds
        self._clock = clock

        self._reserve_script = self._redis.register_script(RESERVE_BUDGET_LUA)
        self._commit_script = self._redis.register_script(COMMIT_BUDGET_LUA)
        self._rollback_script = self._redis.register_script(ROLLBACK_BUDGET_LUA)
        self._status_script = self._redis.register_script(STATUS_BUDGET_LUA)

    def _keys(self, team_id: str) -> list[str]:
        base = f"{self._key_prefix}:{team_id}"
        return [
            f"{base}:spent",
            f"{base}:reserved",
            f"{base}:res_amounts",
            f"{base}:res_exp",
        ]

    @staticmethod
    def _decode(value: bytes | str) -> str:
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    async def reserve(
        self,
        *,
        team_id: str,
        request_id: str,
        estimated_cost_usd: float,
        budget_limit_usd: float,
        now: float | None = None,
    ) -> ReservationResult:
        """Atomically reserve worst-case request cost if within team budget."""
        estimated_micro = _usd_to_micro(estimated_cost_usd)
        limit_micro = _usd_to_micro(budget_limit_usd)
        timestamp = self._clock() if now is None else now

        try:
            raw = await self._reserve_script(
                keys=self._keys(team_id),
                args=[
                    request_id,
                    estimated_micro,
                    limit_micro,
                    timestamp,
                    self._reservation_ttl_seconds,
                ],
            )
        except RedisError:
            if self._fail_closed:
                return ReservationResult(
                    allowed=False,
                    reason="redis_unavailable",
                    spent_usd=0.0,
                    reserved_usd=0.0,
                    remaining_usd=0.0,
                )
            return ReservationResult(
                allowed=True,
                reason="redis_error_fail_open",
                spent_usd=0.0,
                reserved_usd=0.0,
                remaining_usd=budget_limit_usd,
            )

        return ReservationResult(
            allowed=bool(int(raw[0])),
            reason=self._decode(raw[1]),
            spent_usd=_micro_to_usd(int(raw[2])),
            reserved_usd=_micro_to_usd(int(raw[3])),
            remaining_usd=_micro_to_usd(int(raw[4])),
        )

    async def commit(
        self,
        *,
        team_id: str,
        request_id: str,
        actual_cost_usd: float,
    ) -> SettlementResult:
        """Atomically release reservation and add actual cost to spent (idempotent)."""
        actual_micro = _usd_to_micro(actual_cost_usd)
        try:
            raw = await self._commit_script(
                keys=self._keys(team_id),
                args=[request_id, actual_micro],
            )
        except RedisError as exc:
            if self._fail_closed:
                raise BudgetUnavailableError("Budget commit failed: Redis unavailable") from exc
            return SettlementResult(
                settled=False,
                reason="redis_error_fail_open",
                spent_usd=0.0,
                reserved_usd=0.0,
            )

        return SettlementResult(
            settled=bool(int(raw[0])),
            reason=self._decode(raw[1]),
            spent_usd=_micro_to_usd(int(raw[2])),
            reserved_usd=_micro_to_usd(int(raw[3])),
        )

    async def rollback(
        self,
        *,
        team_id: str,
        request_id: str,
    ) -> SettlementResult:
        """Atomically release reservation without charging spent (idempotent)."""
        try:
            raw = await self._rollback_script(
                keys=self._keys(team_id),
                args=[request_id],
            )
        except RedisError as exc:
            if self._fail_closed:
                raise BudgetUnavailableError("Budget rollback failed: Redis unavailable") from exc
            return SettlementResult(
                settled=False,
                reason="redis_error_fail_open",
                spent_usd=0.0,
                reserved_usd=0.0,
            )

        return SettlementResult(
            settled=bool(int(raw[0])),
            reason=self._decode(raw[1]),
            spent_usd=_micro_to_usd(int(raw[2])),
            reserved_usd=_micro_to_usd(int(raw[3])),
        )

    async def get_status(
        self,
        *,
        team_id: str,
        budget_limit_usd: float,
        now: float | None = None,
    ) -> BudgetStatus:
        """Return current spent, reserved, and remaining USD for a team."""
        limit_micro = _usd_to_micro(budget_limit_usd)
        timestamp = self._clock() if now is None else now
        try:
            raw = await self._status_script(
                keys=self._keys(team_id),
                args=[timestamp],
            )
        except RedisError as exc:
            raise BudgetUnavailableError("Budget status failed: Redis unavailable") from exc

        spent_micro = int(raw[0])
        reserved_micro = int(raw[1])
        remaining_micro = max(0, limit_micro - spent_micro - reserved_micro)
        return BudgetStatus(
            spent_usd=_micro_to_usd(spent_micro),
            reserved_usd=_micro_to_usd(reserved_micro),
            remaining_usd=_micro_to_usd(remaining_micro),
        )
