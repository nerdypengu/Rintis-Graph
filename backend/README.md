# Rintis-Graph Backend (`backend/`)

Unified FastAPI backend providing **JWT auth**, **PostgreSQL chat history**, **Redis sliding-window memory**, and the **in-process async LangGraph orchestrator** (`qwen3.5:9b` via Ollama Gateway + Rintis MCP).

## Architecture
- **Publicly exposed:** `backend` on port `8002` (`http://localhost:8002/docs`)
- **Internal Docker Compose only (no host ports):** `postgres` (`5432`) and `redis` (`6379`)
- **In-process Orchestrator:** Async `LangGraph` + `MultiServerMCPClient` runs directly inside `backend` (no separate agent HTTP hop), calling `http://mcp:8000/mcp` and `http://host.docker.internal:8080/v1`.

## Endpoints
- **Auth:**
  - `POST /auth/register` (`{email, password, name}`)
  - `POST /auth/login` (`{email, password}`)
  - `POST /auth/logout` (revokes JWT in Redis)
  - `GET /auth/me`
- **Continuous Chat:**
  - `POST /chats` (create session with optional `title` and `lab_filter`)
  - `GET /chats` (list user's sessions)
  - `GET /chats/{session_id}` (full Postgres message history)
  - `PATCH /chats/{session_id}` (rename or update `lab_filter`)
  - `DELETE /chats/{session_id}` (delete from Postgres + clear Redis cache)
  - `POST /chats/{session_id}/messages` (continuous multi-turn chat)
  - `POST /chats/{session_id}/messages/stream` (continuous SSE streaming)

## Deploy
```powershell
docker compose up -d --build --remove-orphans postgres redis backend
```
