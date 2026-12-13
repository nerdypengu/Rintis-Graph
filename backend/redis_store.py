"""Redis client for hot chat context windows and JWT revocation."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as redis

from config import (
    CHAT_RATE_LIMIT_REQUESTS,
    CHAT_RATE_LIMIT_WINDOW_SECONDS,
    HISTORY_WINDOW,
    REDIS_HISTORY_TTL_SECONDS,
    REDIS_URL,
)

redis_client = redis.from_url(REDIS_URL, decode_responses=True)


def _history_key(session_id: str) -> str:
    return f"chat:hist:{session_id}"


def _revoked_key(jti: str) -> str:
    return f"auth:revoked:{jti}"


async def get_cached_history(session_id: str) -> list[dict[str, str]] | None:
    """Return cached recent turns for a session, or None on cache miss."""
    raw_items = await redis_client.lrange(_history_key(session_id), -HISTORY_WINDOW, -1)
    if not raw_items:
        return None
    return [json.loads(item) for item in raw_items]


async def set_cached_history(session_id: str, turns: list[dict[str, str]]) -> None:
    """Replace Redis sliding window with recent turns from Postgres."""
    key = _history_key(session_id)
    pipe = redis_client.pipeline()
    pipe.delete(key)
    trimmed = turns[-HISTORY_WINDOW:]
    if trimmed:
        pipe.rpush(key, *[json.dumps(t, ensure_ascii=False) for t in trimmed])
        pipe.expire(key, REDIS_HISTORY_TTL_SECONDS)
    await pipe.execute()


async def append_cached_turns(session_id: str, turns: list[dict[str, str]]) -> None:
    """Append new user/assistant turns and keep only the latest HISTORY_WINDOW items."""
    if not turns:
        return
    key = _history_key(session_id)
    pipe = redis_client.pipeline()
    pipe.rpush(key, *[json.dumps(t, ensure_ascii=False) for t in turns])
    pipe.ltrim(key, -HISTORY_WINDOW, -1)
    pipe.expire(key, REDIS_HISTORY_TTL_SECONDS)
    await pipe.execute()


async def clear_cached_history(session_id: str) -> None:
    """Delete cached history when a session is deleted."""
    await redis_client.delete(_history_key(session_id))


async def revoke_token(jti: str, ttl_seconds: int) -> None:
    """Store a revoked JWT ID in Redis until it naturally expires."""
    if ttl_seconds > 0:
        await redis_client.setex(_revoked_key(jti), ttl_seconds, "1")


async def is_token_revoked(jti: str) -> bool:
    """Check whether a JWT ID has been logged out."""
    return bool(await redis_client.exists(_revoked_key(jti)))


def _search_key(cache_key: str) -> str:
    return f"search:searxng:{cache_key}"


async def get_cached_search(cache_key: str) -> dict[str, Any] | None:
    """Return cached SearXNG JSON payload, or None on miss/error."""
    try:
        raw = await redis_client.get(_search_key(cache_key))
        return json.loads(raw) if raw else None
    except Exception:
        return None


async def set_cached_search(cache_key: str, payload: dict[str, Any], ttl_seconds: int) -> None:
    """Cache SearXNG search results in Redis for repeated trend queries."""
    if ttl_seconds <= 0:
        return
    try:
        await redis_client.setex(_search_key(cache_key), ttl_seconds, json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


async def check_and_increment_chat_rate_limit(user_id: str) -> tuple[bool, int]:
    """Fixed-window Redis rate limiter per user; returns (allowed, retry_after_seconds)."""
    if CHAT_RATE_LIMIT_REQUESTS <= 0 or CHAT_RATE_LIMIT_WINDOW_SECONDS <= 0:
        return True, 0
    key = f"ratelimit:chat:{user_id}"
    try:
        count = await redis_client.incr(key)
        if count == 1:
            await redis_client.expire(key, CHAT_RATE_LIMIT_WINDOW_SECONDS)
            ttl = CHAT_RATE_LIMIT_WINDOW_SECONDS
        else:
            ttl = await redis_client.ttl(key)
            if ttl < 0:
                await redis_client.expire(key, CHAT_RATE_LIMIT_WINDOW_SECONDS)
                ttl = CHAT_RATE_LIMIT_WINDOW_SECONDS
        if count > CHAT_RATE_LIMIT_REQUESTS:
            return False, max(int(ttl), 1)
        return True, 0
    except Exception:
        return True, 0
