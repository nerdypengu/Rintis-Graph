"""Backend and in-process orchestrator configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rintis:rintis_secret@postgres:5432/rintis_db",
)
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

GATEWAY_BASE_URL = os.getenv("GATEWAY_BASE_URL", "http://host.docker.internal:8080/v1").rstrip("/")
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY", "")
GATEWAY_MODEL = os.getenv("GATEWAY_MODEL", "qwen3.5:9b")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://mcp:8000/mcp")
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://searxng:8080").rstrip("/")
SEARXNG_CACHE_TTL_SECONDS = int(os.getenv("SEARXNG_CACHE_TTL_SECONDS", "21600"))
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.2"))
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "10"))

JWT_SECRET = os.getenv("JWT_SECRET", "rintis-dev-secret-change-in-prod")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "16"))
REDIS_HISTORY_TTL_SECONDS = int(os.getenv("REDIS_HISTORY_TTL_SECONDS", "86400"))
CHAT_RATE_LIMIT_REQUESTS = int(os.getenv("CHAT_RATE_LIMIT_REQUESTS", "30"))
CHAT_RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("CHAT_RATE_LIMIT_WINDOW_SECONDS", "600"))

_raw_origins = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()] or ["*"]
