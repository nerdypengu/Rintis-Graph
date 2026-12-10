"""Rintis-Graph Backend API (Auth + Postgres + Redis + In-Process LangGraph Orchestrator)."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORS_ORIGINS, GATEWAY_BASE_URL, GATEWAY_MODEL, MCP_SERVER_URL
from db import engine, init_db
from orchestrator import orchestrator
from redis_store import redis_client
from routes_auth import router as auth_router
from routes_chat import router as chat_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize Postgres tables and load MCP tools in-process on startup."""
    await init_db()
    try:
        await orchestrator.initialize()
    except Exception as exc:
        print(f"[startup] Warning: could not connect to MCP at {MCP_SERVER_URL}: {exc}")
    yield
    await redis_client.aclose()
    await engine.dispose()


app = FastAPI(
    title="Rintis-Graph Backend API",
    version="1.0.0",
    description=(
        "Unified public backend for **Rintis-Graph**:\n"
        "- Email + password authentication (`JWT` + Redis revocation)\n"
        "- Persistent chat sessions & messages in PostgreSQL\n"
        "- Hot sliding-window conversation cache in Redis\n"
        "- In-process async LangGraph orchestrator (`qwen3.5:9b` via Ollama Gateway + Rintis MCP)"
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(chat_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Health"])
async def health() -> dict[str, Any]:
    """Check Postgres, Redis, Ollama Gateway, and MCP tool status."""
    pg_ok = False
    redis_ok = False
    gateway_ok = False

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            pg_ok = True
    except Exception:
        pg_ok = False

    try:
        redis_ok = bool(await redis_client.ping())
    except Exception:
        redis_ok = False

    gateway_base = GATEWAY_BASE_URL[:-3] if GATEWAY_BASE_URL.endswith("/v1") else GATEWAY_BASE_URL
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{gateway_base}/health")
            gateway_ok = r.status_code == 200
    except Exception:
        gateway_ok = False

    if not orchestrator.tools:
        try:
            await orchestrator.initialize()
        except Exception:
            pass

    return {
        "status": "ok" if (pg_ok and redis_ok and gateway_ok and orchestrator.tools) else "degraded",
        "postgres": pg_ok,
        "redis": redis_ok,
        "gateway_reachable": gateway_ok,
        "default_model": GATEWAY_MODEL,
        "mcp_server_url": MCP_SERVER_URL,
        "mcp_tools_loaded": [t.name for t in orchestrator.tools],
    }
