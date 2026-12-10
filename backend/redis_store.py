"""Redis client for hot chat context windows and JWT revocation."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as redis

from config import HISTORY_WINDOW, REDIS_HISTORY_TTL_SECONDS, REDIS_URL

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
