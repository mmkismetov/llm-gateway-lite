"""Atomic dual-bucket (RPM + TPM) rate limiter backed by Redis Lua."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

# Atomic dual token-bucket script:
# - KEYS[1]: hash key storing rpm_tokens, tpm_tokens, last_refill
# - ARGV[1]: rpm_limit (requests per minute; bucket capacity)
# - ARGV[2]: tpm_limit (tokens per minute; bucket capacity)
# - ARGV[3]: req_cost (typically 1)
# - ARGV[4]: token_cost (estimated tokens for request)
# - ARGV[5]: now (unix timestamp in seconds, float)
# - ARGV[6]: ttl_seconds (expiration for idle keys)
#
# Returns: {allowed (1|0), reason, remaining_rpm, remaining_tpm, retry_after_seconds}
DUAL_BUCKET_LUA = """
local key = KEYS[1]
local rpm_limit = tonumber(ARGV[1])
local tpm_limit = tonumber(ARGV[2])
local req_cost = tonumber(ARGV[3])
local token_cost = tonumber(ARGV[4])
local now = tonumber(ARGV[5])
local ttl_seconds = tonumber(ARGV[6])

local rpm_rate = rpm_limit / 60.0
local tpm_rate = tpm_limit / 60.0

local data = redis.call("HMGET", key, "rpm_tokens", "tpm_tokens", "last_refill")
local rpm_tokens = tonumber(data[1])
local tpm_tokens = tonumber(data[2])
local last_refill = tonumber(data[3])

if rpm_tokens == nil or tpm_tokens == nil or last_refill == nil then
    rpm_tokens = rpm_limit
    tpm_tokens = tpm_limit
    last_refill = now
else
    local elapsed = now - last_refill
    if elapsed < 0 then
        elapsed = 0
    end
    rpm_tokens = math.min(rpm_limit, rpm_tokens + elapsed * rpm_rate)
    tpm_tokens = math.min(tpm_limit, tpm_tokens + elapsed * tpm_rate)
end

local rpm_ok = rpm_tokens >= req_cost
local tpm_ok = tpm_tokens >= token_cost

if rpm_ok and tpm_ok then
    rpm_tokens = rpm_tokens - req_cost
    tpm_tokens = tpm_tokens - token_cost
    redis.call(
        "HSET",
        key,
        "rpm_tokens", tostring(rpm_tokens),
        "tpm_tokens", tostring(tpm_tokens),
        "last_refill", tostring(now)
    )
    redis.call("EXPIRE", key, ttl_seconds)
    return {1, "ok", tostring(rpm_tokens), tostring(tpm_tokens), "0"}
end

-- Reject atomically without mutating either bucket.
local rpm_wait = 0.0
local tpm_wait = 0.0
if not rpm_ok then
    rpm_wait = (req_cost - rpm_tokens) / rpm_rate
end
if not tpm_ok then
    tpm_wait = (token_cost - tpm_tokens) / tpm_rate
end

local retry_after = math.max(rpm_wait, tpm_wait)
local reason = "rpm"
if (not rpm_ok) and (not tpm_ok) then
    reason = "rpm_and_tpm"
elseif not tpm_ok then
    reason = "tpm"
end

return {0, reason, tostring(rpm_tokens), tostring(tpm_tokens), tostring(retry_after)}
"""


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of an atomic dual-bucket rate-limit check."""

    allowed: bool
    reason: str
    remaining_rpm: float
    remaining_tpm: float
    retry_after_seconds: float


class DualBucketRateLimiter:
    """Enforces per-team RPM and TPM limits atomically in Redis via Lua."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        fail_closed: bool = True,
        key_prefix: str = "ratelimit",
        ttl_seconds: int = 120,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis_client
        self._fail_closed = fail_closed
        self._key_prefix = key_prefix
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._script = self._redis.register_script(DUAL_BUCKET_LUA)

    def _team_key(self, team_id: str) -> str:
        return f"{self._key_prefix}:{team_id}"

    async def check_and_consume(
        self,
        *,
        team_id: str,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
        request_cost: int = 1,
        now: float | None = None,
    ) -> RateLimitResult:
        """Atomically check and consume both RPM and TPM buckets for a team.

        If either bucket lacks capacity, neither bucket is modified.
        If Redis fails and fail_closed is True, the request is rejected.
        """
        if rpm_limit <= 0 or tpm_limit <= 0:
            raise ValueError("rpm_limit and tpm_limit must be positive integers")
        if estimated_tokens < 0 or request_cost <= 0:
            raise ValueError("estimated_tokens must be >= 0 and request_cost must be > 0")

        timestamp = self._clock() if now is None else now
        key = self._team_key(team_id)

        try:
            raw = await self._script(
                keys=[key],
                args=[
                    rpm_limit,
                    tpm_limit,
                    request_cost,
                    estimated_tokens,
                    timestamp,
                    self._ttl_seconds,
                ],
            )
        except RedisError:
            if self._fail_closed:
                return RateLimitResult(
                    allowed=False,
                    reason="redis_unavailable",
                    remaining_rpm=0.0,
                    remaining_tpm=0.0,
                    retry_after_seconds=1.0,
                )
            return RateLimitResult(
                allowed=True,
                reason="redis_error_fail_open",
                remaining_rpm=float(rpm_limit),
                remaining_tpm=float(tpm_limit),
                retry_after_seconds=0.0,
            )

        allowed = bool(int(raw[0]))
        reason = raw[1].decode("utf-8") if isinstance(raw[1], bytes) else str(raw[1])
        remaining_rpm = float(raw[2])
        remaining_tpm = float(raw[3])
        retry_after = float(raw[4])

        # Round retry_after up slightly only if rejected so callers wait long enough
        if not allowed and retry_after > 0:
            retry_after = math.ceil(retry_after * 1000.0) / 1000.0

        return RateLimitResult(
            allowed=allowed,
            reason=reason,
            remaining_rpm=remaining_rpm,
            remaining_tpm=remaining_tpm,
            retry_after_seconds=retry_after,
        )
