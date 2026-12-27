"""Redis-backed rate limiting for RAG Evaluation Framework API."""

from __future__ import annotations

import math
import os
import time

from fastapi import HTTPException, status

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# In-memory fallback when Redis is unavailable
_in_memory_rates: dict[str, list[float]] = {}
_MAX_IN_MEMORY_KEYS = 10_000

# Shared client. Creating (and abandoning) a connection per request leaked
# sockets under load; the client is created once and re-created only if the
# connection drops.
_redis_client = None


def _get_redis():
    """Return a process-wide Redis client, creating it on first use."""
    global _redis_client
    if _redis_client is None:
        import redis.asyncio as aioredis

        _redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
    return _redis_client


async def check_rate_limit(
    api_key_id: str,
    max_requests: int = 100,
    window_seconds: int = 3600,
) -> None:
    """Check if the request exceeds the rate limit.

    Uses Redis when available, falls back to in-memory.

    Raises HTTPException 429 if rate limit exceeded.
    """
    global _redis_client
    try:
        import redis.exceptions  # noqa: F401  (ensures the package is importable)

        r = _get_redis()
        await _check_redis_rate_limit(r, api_key_id, max_requests, window_seconds)
    except HTTPException:
        # A genuine rate-limit rejection from Redis must propagate; catching
        # it would silently ignore the Redis limit.
        raise
    except Exception:
        # Connection problem: drop the shared client so the next request
        # reconnects, and enforce locally until Redis recovers.
        _redis_client = None
        _check_memory_rate_limit(api_key_id, max_requests, window_seconds)


async def _check_redis_rate_limit(
    r,
    api_key_id: str,
    max_requests: int,
    window_seconds: int,
) -> None:
    """Check rate limit using Redis sorted sets."""
    key = f"rate_limit:{api_key_id}"
    now = time.time()
    window_start = now - window_seconds

    # Remove expired entries
    await r.zremrangebyscore(key, 0, window_start)

    # Count recent requests
    count = await r.zcard(key)

    if count >= max_requests:
        # Retry when the oldest request in the window expires, not the full window.
        oldest = await r.zrange(key, 0, 0, withscores=True)
        if oldest:
            retry_after = max(1, int(math.ceil(oldest[0][1] + window_seconds - now)))
        else:
            retry_after = max(1, int(math.ceil(window_seconds)))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    # Record this request
    await r.zadd(key, {str(now): now})
    await r.expire(key, window_seconds)


def _prune_memory_rates() -> None:
    """Bound the in-memory fallback map to avoid unbounded growth."""
    if len(_in_memory_rates) <= _MAX_IN_MEMORY_KEYS:
        return
    cutoff = time.time() - 3600
    stale = [key for key, stamps in _in_memory_rates.items() if not stamps or stamps[-1] <= cutoff]
    for key in stale:
        _in_memory_rates.pop(key, None)
    while len(_in_memory_rates) > _MAX_IN_MEMORY_KEYS:
        _in_memory_rates.pop(next(iter(_in_memory_rates)), None)


def _check_memory_rate_limit(
    api_key_id: str,
    max_requests: int,
    window_seconds: int,
) -> None:
    """Fallback in-memory rate limit check."""
    now = time.time()
    window_start = now - window_seconds

    timestamps = _in_memory_rates.get(api_key_id)
    if timestamps is None:
        timestamps = []
        _in_memory_rates[api_key_id] = timestamps

    # Filter recent timestamps (in place, preserving ascending order)
    timestamps[:] = [t for t in timestamps if t > window_start]

    if len(timestamps) >= max_requests:
        oldest = timestamps[0] if timestamps else now
        retry_after = max(1, int(math.ceil(oldest + window_seconds - now)))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    timestamps.append(now)
    _prune_memory_rates()


async def ping_redis() -> bool:
    """Return True if the shared Redis client answers PING.

    Uses the process-wide client (no per-call connection leak); resets the
    client on failure so the next call reconnects.
    """
    global _redis_client
    try:
        import redis.exceptions  # noqa: F401

        client = _get_redis()
        await client.ping()
        return True
    except Exception:
        _redis_client = None
        return False
