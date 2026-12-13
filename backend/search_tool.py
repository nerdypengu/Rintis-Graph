"""Async SearXNG trend & real-world problem lookup tool with Redis caching."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

import httpx
from langchain_core.tools import tool

from config import SEARXNG_CACHE_TTL_SECONDS, SEARXNG_URL
from redis_store import get_cached_search, set_cached_search

_FOCUS_CONFIG: dict[str, dict[str, Any]] = {
    "general": {
        "engines": "bing news,duckduckgo news,openalex,semantic scholar",
        "supports_time_range": False,
    },
    "news": {
        "engines": "bing news,duckduckgo news",
        "supports_time_range": True,
    },
    "science": {
        "engines": "openalex,semantic scholar,arxiv,pubmed,crossref",
        "supports_time_range": False,
    },
}


def _clean_text(text: str, max_len: int = 280) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


@tool
async def search_current_trends(
    query: str,
    focus: Literal["general", "news", "science"] = "general",
    time_range: Literal["month", "year"] = "year",
    max_results: int = 5,
) -> dict[str, Any]:
    """Search external web/news or recent scientific literature via internal SearXNG.

    Use ONLY when the user asks about current real-world problems, industry challenges,
    or recent 2025-2026 research trends related to a topic or offered thesis title.
    """
    clean_query = " ".join((query or "").split())
    if not clean_query:
        return {"query": query, "results": [], "error": "Empty search query."}

    mode = focus if focus in _FOCUS_CONFIG else "general"
    cfg = _FOCUS_CONFIG[mode]
    limit = min(max(int(max_results), 1), 8)
    tr = time_range if time_range in ("month", "year") else "year"

    digest = hashlib.sha256(
        f"v2|{clean_query.lower()}|{mode}|{tr}|{limit}".encode("utf-8")
    ).hexdigest()
    cached = await get_cached_search(digest)
    if cached is not None:
        return {**cached, "cached": True}

    params: dict[str, Any] = {
        "q": clean_query,
        "format": "json",
        "engines": cfg["engines"],
    }
    if cfg["supports_time_range"]:
        params["time_range"] = tr

    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.get(f"{SEARXNG_URL}/search", params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        return {
            "query": clean_query,
            "focus": mode,
            "time_range": tr if cfg["supports_time_range"] else None,
            "results": [],
            "error": f"SearXNG lookup failed: {exc}",
        }

    # If strict news time_range returned 0 items, retry once without time_range
    if cfg["supports_time_range"] and not data.get("results"):
        fallback_params = {k: v for k, v in params.items() if k != "time_range"}
        try:
            async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
                resp = await client.get(f"{SEARXNG_URL}/search", params=fallback_params)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            pass

    seen_urls: set[str] = set()
    compact_results: list[dict[str, Any]] = []
    for item in data.get("results", []):
        url = (item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        compact_results.append({
            "title": _clean_text(str(item.get("title") or ""), max_len=160),
            "url": url,
            "published_date": item.get("publishedDate") or None,
            "engine": item.get("engine") or None,
            "snippet": _clean_text(str(item.get("content") or ""), max_len=280),
        })

    # Prefer recent 2024-2026 dated items first when available, preserving upstream rank within tiers
    def _recency_rank(row: dict[str, Any]) -> tuple[int, str]:
        dt = str(row.get("published_date") or "")
        yr = dt[:4] if len(dt) >= 4 and dt[:4].isdigit() else ""
        if yr in ("2026", "2025"):
            return (2, dt)
        if yr == "2024":
            return (1, dt)
        return (0, dt)

    compact_results.sort(key=_recency_rank, reverse=True)
    compact_results = compact_results[:limit]

    payload = {
        "query": clean_query,
        "focus": mode,
        "time_range": tr if cfg["supports_time_range"] else None,
        "cached": False,
        "results": compact_results,
    }
    if compact_results:
        await set_cached_search(digest, payload, SEARXNG_CACHE_TTL_SECONDS)
    return payload
