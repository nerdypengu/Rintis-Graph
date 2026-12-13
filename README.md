# Rintis-Graph MCP Server

An MCP (Model Context Protocol) server backed by a **Neo4j Knowledge Graph**, **FastRP graph embeddings**, and **Qwen3 (`qwen3-embedding:4b`)** semantic search for ITS Information Systems final theses, labs, lecturers, and offered research topics.

## Project Structure
- `src/` — MCP & REST runtime (`config.py`, `recommender.py`, `mcp_server.py`, `api_server.py`, `test_mcp_client.py`)
- `backend/` — Unified FastAPI backend (JWT auth, PostgreSQL persistence, Redis context & search cache, in-process LangGraph orchestrator, SearXNG search tool)
- `searxng/` — Internal SearXNG engine configuration (`settings.yml`) used by `search_current_trends`
- `scripts/` — Reproducible dataset & Neo4j/FastRP build/evaluation pipeline (`resolve_entities.py` → `build_graph.py` → `train_fastrp.py` → `evaluate_fastrp.py` → `evaluate_gaps.py`)
- `Dataset/` — Raw and resolved datasets + cached embeddings
- `docs/` — Design notes (e.g. [`research_gap_detection.md`](docs/research_gap_detection.md))

> The web **frontend is a separate client application** and is not part of this repository. It only talks to the backend's public REST/SSE API (see [System Architecture](#system-architecture)).

---

## System Architecture

### Overview

```mermaid
flowchart LR
    U["User (browser)"] --> FE["Frontend (separate app)"]
    FE -- "HTTPS: REST + SSE, JWT" --> BE["Backend API (FastAPI :8002)"]

    subgraph BEBOX["Backend container"]
        BE --> AUTH["Auth (JWT)"]
        BE --> ORCH["LangGraph orchestrator (ReAct agent)"]
    end

    BE <--> PG[("PostgreSQL: users, sessions, messages")]
    BE <--> RD[("Redis: history cache, revoked tokens, search cache")]
    ORCH -- "OpenAI-compatible API" --> GW["Ollama Gateway: qwen3.5 chat LLM"]
    ORCH -- "MCP over streamable HTTP + lab_filter_interceptor" --> MCP["MCP Server (:8000)"]
    ORCH -- "search_current_trends" --> SRX["SearXNG (:8080): web, news & literature"]
    MCP --> REC["RintisRecommender"]
    REC --> N4J[("Neo4j + GDS: Knowledge Graph + FastRP")]
    REC -- "embed query" --> OLL["Ollama: qwen3-embedding:4b"]
```

| Layer | Component | Role |
|---|---|---|
| Presentation | **Frontend** (separate repo/app) | Login, chat UI, lab filter, renders streamed tokens and tool usage. Never talks to Neo4j or the LLM directly. |
| Application | **Backend** (`backend/`, FastAPI, port `8002`) | Auth, chat sessions, history, and runs the LangGraph orchestrator + `search_current_trends`. Exposed publicly via `cloudflared-backend`. |
| State | **PostgreSQL** | Permanent storage of users, chat sessions, and messages (including `tools_used`). |
| State | **Redis** | Hot sliding window of recent turns per session (`HISTORY_WINDOW`), JWT revocation list, and cached SearXNG results (`SEARXNG_CACHE_TTL_SECONDS`). |
| Reasoning | **Ollama Gateway** (chat LLM) | Decides when to call tools and writes the final answer. |
| External Search | **SearXNG** (`searxng/`, port `8080` internal) | Internal meta-search (`bing news`, `duckduckgo news`, `openalex`, `semantic scholar`, `arxiv`, `pubmed`, `crossref`) backing `search_current_trends`. |
| Tools | **MCP Server** (`src/mcp_server.py`, port `8000`) | Exposes 4 KG tools: `recommend_lecturers`, `find_related_theses`, `explore_research_gaps`, `get_department_overview`. |
| Data | **Neo4j + GDS** | Knowledge graph, vector indexes, FastRP embeddings. |
| Embeddings | **Ollama** (`qwen3-embedding:4b`) | Embeds user queries for vector search. |

### Backend API (consumed by the frontend)

| Endpoint | Purpose |
|---|---|
| `POST /auth/register`, `POST /auth/login` | Create account / log in, returns a JWT. |
| `POST /auth/logout`, `GET /auth/me` | Revoke the JWT in Redis / get the current profile. |
| `POST /chats`, `GET /chats` | Create / list the user's chat sessions. |
| `GET /chats/{id}`, `PATCH /chats/{id}`, `DELETE /chats/{id}` | Read full history, rename or change default lab filter, delete. |
| `POST /chats/{id}/messages` | Send a message, get the full reply in one response. |
| `POST /chats/{id}/messages/stream` | Same, but streamed as Server-Sent Events: `tool_start`, `tool_end`, `token`, `done`, `error`. |
| `GET /health` | Status of Postgres, Redis, the LLM gateway, and loaded MCP tools. |

All `/chats` routes require `Authorization: Bearer <JWT>`.

### Chat Request Flow (step by step)

1. **Frontend** sends the user's message (and optional `lab_filter`) to `POST /chats/{id}/messages/stream` with the JWT.
2. **Backend** verifies the JWT (and that it is not revoked in Redis) and checks the session belongs to the user.
3. **History load:** recent turns come from Redis; on a cache miss they are reloaded from PostgreSQL and the cache is warmed.
4. **Orchestrator** (`backend/orchestrator.py`) takes over (see below) and streams events back.
5. **Backend** forwards each event to the frontend as SSE, so the UI can show "calling tool..." and live tokens.
6. On `done`, the user and assistant messages (plus `tools_used`) are saved to PostgreSQL and appended to the Redis cache.

### LangChain / LangGraph Orchestrator

The orchestrator is a **middleman loop**, not a decision-maker: it connects the chat LLM to the MCP tools and runs whatever tool the LLM asks for. It does not write Cypher and has no separate intent classifier.

1. **Startup:** connects to the MCP server (`MultiServerMCPClient` with `lab_filter_interceptor`) to load the 4 Neo4j MCP tools, and appends the local `search_current_trends` tool (`backend/search_tool.py`).
2. **Build the agent:** a LangGraph ReAct agent (`create_react_agent`) is created with the chat LLM, the 5 tools, and `SYSTEM_PROMPT` (`backend/prompts.py`: tool-selection rules, strict language matching, KG-vs-external separation, no-fabrication rules).
3. **Pre-turn context & heuristics:** before calling the LLM, three lightweight Python helpers run:
   - `resolve_auto_lab_filter()`: detects an unambiguous lab mention (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full name) from the current message or recent user history, and clears it on phrases like `"semua lab"`, `"all labs"`, or multi-lab comparisons.
   - `detect_response_language()`: scores Indonesian vs. English cues (with history fallback) to lock the reply language even when thesis titles in tool outputs are in another language.
   - `should_enable_thinking()`: enables deeper reasoning for long queries (`>= 220` chars or `>= 35` words) or keywords like `gap`, `ide`, `abstrak`, `novel`, `trend`, `tren`, `terkini`, `isu`, `masalah`, `real-world`. It does not choose tools.
4. **Assemble messages:** history from Redis/Postgres + the new message (prefixed with `[Preferred Lab Filter: ...]` and `[Response Language: ...]` when detected).
5. **LLM turn:** the LLM reads the system prompt, tool descriptions, and conversation, then either answers directly or emits a **tool call** with JSON arguments (e.g. `recommend_lecturers(...)` or `search_current_trends(...)`). Tool choice and arguments are produced by the LLM itself.
6. **Tool execution:** LangGraph pauses and runs the requested tool:
   - **MCP tools:** `lab_filter_interceptor` reads the active lab from a `ContextVar` and automatically injects `lab_filter` / `lab_name` if the LLM omitted it, then `recommender.py` embeds the query and runs fixed Neo4j Cypher queries.
   - **`search_current_trends`:** checks Redis (`search:searxng:<sha256>`), queries internal `rintis-searxng` on cache miss, prioritizes `2024–2026` items, and caches the payload.
7. **Loop:** the LLM may chain tools (e.g. `explore_research_gaps` / `get_department_overview`, then `search_current_trends` or `recommend_lecturers`). Bounded by `AGENT_RECURSION_LIMIT`.
8. **Final answer:** with no more tool calls, the LLM writes the grounded reply; `<think>` blocks are stripped and `reply`, `tools_used`, `detected_lab`, and `thinking_used` are returned/streamed to the user.

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant BE as Backend
    participant R as Redis / Postgres
    participant AG as LangGraph agent
    participant LLM as Chat LLM
    participant MCP as MCP server + Neo4j
    participant SRX as SearXNG

    FE->>BE: POST /chats/{id}/messages/stream (JWT)
    BE->>R: load recent history
    BE->>AG: history + message + auto lab filter + reply language
    loop until no more tool calls
        AG->>LLM: system prompt + 5 tools + messages
        LLM-->>AG: tool call (name + JSON args) or final text
        alt KG tool
            AG->>MCP: run tool (lab_filter_interceptor)
            MCP-->>AG: Neo4j JSON result
        else External trend search
            AG->>SRX: search_current_trends (Redis cached)
            SRX-->>AG: web / news / literature JSON
        end
        AG-->>BE: tool_start / tool_end events
    end
    AG-->>BE: final reply tokens
    BE-->>FE: SSE: tool_start, tool_end, token, done
    BE->>R: save both turns
```

---

## 1. Connecting to the MCP Server

### Option A: Remote Streamable HTTP (via Cloudflare Tunnel)
Use this URL from any MCP-compatible AI client or SDK that supports **Streamable HTTP**:

- **Interactive Docs (Swagger UI):** `https://<your-tunnel>.trycloudflare.com/docs`
- **MCP Endpoint:** `https://<your-tunnel>.trycloudflare.com/mcp`
- **Transport:** `streamable-http` (stateless)

> **Note:** The `trycloudflare.com` URL is a quick tunnel and changes if the `rintis-cloudflared` container is recreated. Run `docker logs rintis-cloudflared` on the host to check the current URL, or configure a permanent Cloudflare Tunnel token (see [Docker & Operations](#5-docker--operations)).

### Option B: Local HTTP (Same Machine)
- **Endpoint:** `http://localhost:8000/mcp`
- **Transport:** `streamable-http`

### Option C: Local `stdio` (Direct Python Subprocess)
```json
{
  "mcpServers": {
    "rintis-graph": {
      "command": "<path-to-repo>/Rintis-Graph/venv/Scripts/python.exe",
      "args": [
        "<path-to-repo>/Rintis-Graph/src/mcp_server.py"
      ]
    }
  }
}
```

---

## 2. Available MCP Tools

### `recommend_lecturers`
Recommends ITS Information Systems lecturers for a student's thesis idea or abstract using a hybrid of Qwen3 vector search, full-text acronym matching, FastRP graph embeddings, and explicit lecturer research topics.

- **Parameters:**
  - `query_text` (`string`, required): Topic, idea, or draft abstract (Indonesian or English).
  - `lab_filter` (`string | null`, default `null`): Restrict recommendations to one lab. Accepts abbreviations (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`) or full/partial lab names.
  - `top_k` (`int`, default `5`): Number of ranked lecturers to return.
- **Returns:**
  - `recommended_lecturers`: Ranked list with `name`, `full_name`, `lab_affiliation`, `jabatan`, `email`, `profile_url`, `research_topics`, `score`, `score_breakdown` (`fastrp_similarity`, `topic_alignment`, `seed_thesis_hits`, `exact_topic_hits`, `offered_title_hits`, `lab_alignment`), `evidence_theses`, and `matching_offered_titles`.
  - `seed_theses_used`: Top matching theses used to anchor the recommendation.
  - `matched_topics`: Top-6 global `Topic` nodes closest to `query_text`.

---

### `find_related_theses`
Retrieves past final theses semantically related to a topic, idea, or abstract.

- **Parameters:**
  - `query_text` (`string`, required): Search topic or abstract.
  - `lecturer_name` (`string | null`, default `null`): Filter theses supervised by a specific lecturer (case-insensitive substring).
  - `lab_name` (`string | null`, default `null`): Filter by lab (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).
  - `top_k` (`int`, default `5`): Number of theses to return.
- **Returns:** List of theses with `uri`, `title`, `abstract`, `keywords`, `lab_affiliation`, `supervisors`, `authors`, and `similarity_score`.

---

### `explore_research_gaps`
Gathers related past theses, matching lab focuses, actively offered lecturer titles (`OfferedTitle`), and under-explored topics so an AI can synthesize grounded, non-duplicative thesis ideas.

- **Parameters:**
  - `topic_or_abstract` (`string`, required): Area of interest or draft abstract.
  - `lab_name` (`string | null`, default `null`): Scopes `existing_related_theses`, `semantically_related_topics`, `underexplored_topics_in_area`, `structural_hole_pairs`, and `matching_offered_titles` to a specific lab (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).
  - `top_k_theses` (`int`, default `8`): Number of existing related theses to include.
- **Returns:**
  - `matching_labs`: Top-3 matching labs and their `lab_focus`.
  - `matching_offered_titles`: Relevant active research proposals from lecturers (`title`, `topic`, `note`, `lecturer`, `ta_pkm`, `tesis`, `similarity`), diversified (`max 2` per lecturer) with placeholder titles filtered out.
  - `existing_related_theses`: Related past theses with `year` and `abstract_snippet`.
  - `semantically_related_topics` & `underexplored_topics_in_area`: Topics with `<= 2` existing theses (prioritizing lecturer-backed and recent topics).
  - `structural_hole_pairs`: Zero-co-occurrence topic pairs scored by FastRP bridge proximity, common neighbors, and query similarity (filtering synonyms `>= 0.70`).

---

### `get_department_overview`
Lists Information Systems labs (or a single lab when `lab_name` is passed), their focus areas, thesis counts, and active lecturers with their `research_topics`.

- **Parameters:**
  - `lab_name` (`string | null`, default `null`): Optional lab filter (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).
- **Lab Abbreviations Supported Across Tools:**
  - `IKTI` — `Infrastruktur dan Keamanan Teknologi Informasi`
  - `MSI` — `Manajemen Sistem Informasi`
  - `RDIB` — `Rekayasa Data dan Inteligensi Bisnis`
  - `ADDI` — `Akuisisi Data dan Diseminasi Informasi`
  - `SE` — `Sistem Enterprise`

---

### Backend Agent Search Tool: `search_current_trends` (`backend/search_tool.py`)
Registered directly on the backend LangGraph orchestrator (not exposed on the MCP server) and backed by the internal `searxng` service + Redis cache:

- **When used:** Only when the user asks about current real-world problems, industry challenges, or recent `2025–2026` research trends—always kept separate from ITS Knowledge Graph citations and returned with clickable `[title](url)` links.
- **Parameters:**
  - `query` (`string`, required): Search query.
  - `focus` (`"general" | "news" | "science"`, default `"general"`): Selects SearXNG engine presets (`bing news`, `duckduckgo news`, `openalex`, `semantic scholar`, `arxiv`, `pubmed`, `crossref`).
  - `time_range` (`"month" | "year"`, default `"year"`): Applied on `"news"` queries (falls back without `time_range` if empty).
  - `max_results` (`int`, default `5`, clamped `1..8`): Caps returned results after prioritizing `2024–2026` dated items.

---

## 3. Calling Tools With Filters (Examples)

### Python MCP Client (`streamable-http`)
```python
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

MCP_URL = "https://<your-tunnel>.trycloudflare.com/mcp"

async def main():
    async with streamable_http_client(MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Recommend lecturers filtered to a specific lab (IKTI, MSI, RDIB, ADDI, or SE)
            rec = await session.call_tool(
                "recommend_lecturers",
                arguments={
                    "query_text": "machine learning for IoT network security",
                    "lab_filter": "IKTI",
                    "top_k": 5,
                },
            )
            print(rec.content[0].text)

            # 2. Find related theses filtered by lecturer and/or lab
            theses = await session.call_tool(
                "find_related_theses",
                arguments={
                    "query_text": "explainable AI healthcare",
                    "lecturer_name": "Retno",
                    "lab_name": "RDIB",
                    "top_k": 5,
                },
            )
            print(theses.content[0].text)

            # 3. Explore research gaps & offered titles inside a lab
            gaps = await session.call_tool(
                "explore_research_gaps",
                arguments={
                    "topic_or_abstract": "supply chain optimization with system dynamics",
                    "lab_name": "SE",
                    "top_k_theses": 5,
                },
            )
            print(gaps.content[0].text)

asyncio.run(main())
```

### REST API (`curl` / Swagger `/docs`)
```bash
# Recommend lecturers in IKTI lab
curl -X POST https://<your-tunnel>.trycloudflare.com/api/recommend-lecturers \
  -H "Content-Type: application/json" \
  -d '{"query_text": "machine learning for IoT network security", "lab_filter": "IKTI", "top_k": 5}'

# Find related theses supervised by Bambang in IKTI lab
curl -X POST https://<your-tunnel>.trycloudflare.com/api/related-theses \
  -H "Content-Type: application/json" \
  -d '{"query_text": "deteksi intrusi", "lecturer_name": "Bambang", "lab_name": "IKTI", "top_k": 5}'

# Explore research gaps in SE lab
curl -X POST https://<your-tunnel>.trycloudflare.com/api/research-gaps \
  -H "Content-Type: application/json" \
  -d '{"topic_or_abstract": "supply chain optimization", "lab_name": "SE", "top_k_theses": 5}'
```

---

## 4. Testing the Server

### Python Test Client
Test the remote Cloudflare URL:
```powershell
.\venv\Scripts\python.exe src\test_mcp_client.py --url https://<your-tunnel>.trycloudflare.com/mcp "cybersecurity ai"
```

Or test local `stdio`:
```powershell
.\venv\Scripts\python.exe src\test_mcp_client.py "explainable AI for healthcare"
```

### MCP Inspector (Interactive UI)
```powershell
npx @modelcontextprotocol/inspector <path-to-repo>/Rintis-Graph/venv/Scripts/python.exe <path-to-repo>/Rintis-Graph/src/mcp_server.py
```

---

## 5. Docker & Operations

### Prerequisites
- Copy `backend/.env.example` to `backend/.env` and configure secrets (`JWT_SECRET`, `GATEWAY_API_KEY`, `TUNNEL_TOKEN`, etc.).
- Create a local Python virtual environment and install dependencies (`python -m venv venv`, then `pip install -r requirements.txt` and `pip install -r requirements-mcp.txt`).
- Host `ollama` running on port `11434` with `qwen3-embedding:4b` pulled.
- Neo4j container (`rintis-neo4j`) populated with the knowledge graph and FastRP embeddings (see [Knowledge Graph & FastRP Build Pipeline](#6-knowledge-graph--fastrp-build-pipeline-scripts)).

### Commands
```powershell
# Start / rebuild all services (neo4j, mcp, cloudflared, searxng, postgres, redis, backend, cloudflared-backend)
docker compose up -d --build

# Check current public Cloudflare Tunnel URL for MCP
docker logs rintis-cloudflared --tail 30

# Check backend Cloudflare Tunnel logs
docker logs rintis-cloudflared-backend --tail 30

# Check MCP or backend server logs
docker logs rintis-mcp --tail 30
docker logs rintis-backend --tail 30
```

### Switching to a Permanent Cloudflare Domain
In `docker-compose.yml`, replace the `cloudflared` service `command` with `tunnel --no-autoupdate run` and pass `TUNNEL_TOKEN` via `env_file` (as done in `cloudflared-backend`), pointing your Cloudflare Zero Trust tunnel public hostname to `http://mcp:8000` (or `http://backend:8002` for the backend).

---

## 6. Knowledge Graph & FastRP Build Pipeline (`scripts/`)

Run these steps in order using the project `venv` (`.\venv\Scripts\python.exe`) with `rintis-neo4j` (Neo4j + GDS) and `ollama` (`qwen3-embedding:4b`) running:

1. **Entity Resolution & Author Lab Tracking (`scripts/resolve_entities.py`)**
   - Normalizes raw repository contributor strings and matches them against the 40 department lecturers in `Dataset/dosen_its_si.json` using exact + `rapidfuzz` matching.
   - Moves student authors mistakenly listed in `contributors` back to `authors`, removes external/non-department supervisors (and theses with 0 department lecturers left), and assigns each `Author` a `lab_affiliation` tracked from their first matched lecturer contributor.
   - Outputs `Dataset/contributor_mapping.json` and `Dataset/resolved_dataset.json` (`1,038` theses, `1,033` authors).

2. **Parse Lecturer Offered Topics PDF (`scripts/parse_offered_topics.py`)**
   - Extracts offered research topics and titles from `Dataset/Raw/Penawaran Judul Penelitian Dosen Untuk TA - Tesis - Disertasi (1).pdf` into `Dataset/dosen_offered_topics.json` (`187` offered titles across `22` lecturers).

3. **Generate Semantic Text Embeddings (`scripts/embed_dataset.py`)**
   - Calls local Ollama (`qwen3-embedding:4b`, `2,560` dims) in batches to embed all `Lab`, `Topic`, and `Thesis` (`title + keywords + abstract`) items, caching vectors in `Dataset/embeddings_cache.npz` and `Dataset/embeddings_index.json`.

4. **Ingest Core Graph & Vector Indexes (`scripts/build_graph.py`)**
   - Creates uniqueness constraints and cosine vector indexes (`thesis_embedding_idx`, `topic_embedding_idx`, `lab_embedding_idx`) in Neo4j.
   - Loads `Lab` (`5`), `Lecturer` (`40`), `Author` (`1,033`), `Thesis` (`1,038`), and `Topic` nodes with `AFFILIATED_WITH`, `EXPERT_IN`, `SUPERVISED`, `AUTHORED`, and `HAS_TOPIC` edges.
   - *(Also ensure the full-text index exists for acronym queries like `BISINDO`: `CREATE FULLTEXT INDEX thesis_fulltext_idx IF NOT EXISTS FOR (t:Thesis) ON EACH [t.title, t.abstract]`.)*

5. **Ingest Offered Titles & Clean Noisy Topics (`scripts/ingest_offered_topics.py`, `scripts/clean_topics.py`)**
   - Embeds and loads `187` `OfferedTitle` nodes (`OFFERS_RESEARCH`, `HAS_TOPIC`) and promotes explicit `EXPERT_IN` links (`31/40` lecturers).
   - Removes malformed citation/URL/symbol `Topic` nodes (`clean_topics.py`).

6. **Build Semantic Graph Bridges & PCA Features**
   - `scripts/add_similar_topics.py`: Connects `Topic` pairs with cosine similarity `>= 0.82` (top-5 per topic) via `SIMILAR_TOPIC` edges to bridge Indonesian/English synonyms.
   - `scripts/add_similar_theses.py`: Connects `Thesis` pairs with cosine similarity `>= 0.72` (top-5 per thesis) via `SIMILAR_THESIS` edges.
   - `scripts/add_pca_features.py`: Compresses the `2,560`-dim Qwen3 embeddings via SVD/PCA to `128`-dim `text_pca` vectors on `Lab`, `Topic`, `Thesis`, and `OfferedTitle` nodes (and creates `offered_title_embedding_idx`). `Lecturer` nodes receive zero vectors so their embeddings are learned from graph neighbors.

7. **Train Weighted FastRP Embeddings (`scripts/train_fastrp.py`)**

   FastRP is **not trained with gradient descent** (no epochs or loss). It is a single deterministic linear-algebra pass inside Neo4j GDS, so "training" here means computing embeddings once and writing them to `fastrp_embedding`.

   - **Relationship weights:** `EXPERT_IN=2.5`, `OFFERS_RESEARCH=2.2`, `SUPERVISED=1.2` (main supervisor) / `0.8` (co-supervisor), `HAS_TOPIC=1.0`, `SIMILAR_TOPIC` / `SIMILAR_THESIS` = cosine score, `AFFILIATED_WITH=0.3`.
   - **Projection:** all 5 node types (`Lab`, `Lecturer`, `Thesis`, `OfferedTitle`, `Topic`) and 7 relationship types are projected as **undirected** weighted edges (`5,684` nodes, `28,276` relationships).
   - **FastRP parameters** (`gds.fastRP.write`):

     | Parameter | Value | Meaning |
     |---|---|---|
     | `embedding_dimension` | `512` | Size of the output vector. |
     | `feature_properties` | `['text_pca']` | `128`-dim Qwen3 PCA vector used as node features. |
     | `property_ratio` | `0.85` | `85%` of the 512 dims come from projecting `text_pca`, `15%` from a random per-node projection (topology). |
     | `iteration_weights` | `[0.0, 1.0, 0.7, 0.3]` | Hop 0 ignored, hop 1 = `1.0`, hop 2 = `0.7`, hop 3 = `0.3`. |
     | `normalization_strength` | `-0.5` | Dampens high-degree hub nodes (popular lecturers / broad topics). |
     | `random_seed` | `42` | Reproducible output. |

   - **Why hop 0 is `0.0`:** `Lecturer` nodes have a zero `text_pca`, so a hop-0 term would only add noise. A lecturer's vector is built entirely from neighbours (topics, offered titles, lab, supervised theses). In testing, non-zero hop-0 weights lowered every metric.
   - **Why `property_ratio=0.85`:** it beat `0.70` on the Fold 1 sweep, though the 5-fold gain was small. Most of the final improvement came from z-score calibration and the `0.80 / 0.20` blend (see step 8).

8. **Evaluate FastRP (`scripts/evaluate_fastrp.py`)**

   A **5-fold cross-validation and ablation benchmark** over all `1,038` theses. It runs on temporary in-memory GDS projections, so the live `fastrp_embedding` property is never touched.

   **Protocol (cold-start thesis → supervisor):**
   1. Shuffle theses (seed `42`) and split into 5 folds (about `207` theses each).
   2. For each fold, hide **all** `SUPERVISED` edges of the test theses, so each looks like a new thesis with no advisor yet.
   3. Re-project the graph, compute embeddings, and score every test thesis against all `40` lecturers.
   4. Rank the lecturers and compare with the true supervisors. Metrics are averaged over folds (`mean ± std`).

   **Methods compared:**

   | Method | What it is |
   |---|---|
   | `random` | Random scores (floor). |
   | `popularity` | Most-supervising lecturer in the training split (non-semantic baseline). |
   | `graph_only_fastrp` | FastRP on topology only (no `text_pca`, no `SIMILAR_THESIS`). |
   | `text_pca_128_only` | Cosine similarity on the same `128`-dim PCA vectors, no graph. |
   | `text_only_qwen3` | Cosine similarity on full `2,560`-dim Qwen3 vectors against each lecturer's centroid (train theses + topics + offered titles). |
   | `hybrid_fastrp_no_sim_thesis` | FastRP with `text_pca` + graph, without `SIMILAR_THESIS` edges. |
   | `hybrid_fastrp_full` | FastRP with `text_pca` + graph + `SIMILAR_THESIS` edges. |
   | `ensemble_qwen3_plus_fastrp` | `0.80 × z(Qwen3 text) + 0.20 × z(hybrid FastRP)`, with scores z-scored per thesis before blending. |

   **Results (5-fold mean, from `fastrp_evaluation_results.csv`; per-fold values in `fastrp_evaluation_folds.csv`):**

   | Method | AUC-ROC | PR-AUC | PR-AUC (z) | MAP | Hit@1 | Hit@3 | Hit@5 | MRR |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `random` | 0.5143 | 0.0343 | 0.0356 | 0.1187 | 0.0328 | 0.1137 | 0.1773 | 0.1310 |
   | `popularity` | 0.6838 | 0.0613 | 0.0613 | 0.1997 | 0.0790 | 0.2052 | 0.3420 | 0.2140 |
   | `graph_only_fastrp` | 0.6851 | 0.1608 | 0.1598 | 0.3133 | 0.2178 | 0.3777 | 0.4605 | 0.3443 |
   | `text_pca_128_only` | 0.8976 | 0.3538 | 0.4467 | 0.6252 | 0.5318 | 0.7756 | 0.8536 | 0.6686 |
   | `text_only_qwen3` | 0.8667 | 0.3224 | **0.4799** | **0.6354** | **0.5404** | 0.7794 | 0.8555 | **0.6774** |
   | `hybrid_fastrp_no_sim_thesis` | 0.8830 | 0.3447 | 0.4059 | 0.5785 | 0.4788 | 0.7129 | 0.8035 | 0.6213 |
   | `hybrid_fastrp_full` | 0.8904 | 0.3519 | 0.4230 | 0.5839 | 0.4836 | 0.7274 | 0.8102 | 0.6283 |
   | **`ensemble_qwen3_plus_fastrp`** | **0.9189** | **0.4791** | 0.4825 | **0.6356** | 0.5375 | **0.7833** | **0.8603** | 0.6764 |

   **Metric guide:**
   - **Hit@K:** share of theses where at least one true supervisor is in the top `K` of `40` candidates.
   - **MRR:** mean of `1 / rank` of the first true supervisor.
   - **MAP:** average precision per thesis, which also rewards ranking co-supervisors high.
   - **AUC-ROC:** chance that a true `(thesis, supervisor)` pair outscores a false pair (all pairs pooled).
   - **PR-AUC:** precision-recall area on the pooled pairs. Only about `3%` are positive, so random is about `0.033`.
   - **PR-AUC (z):** PR-AUC after z-scoring each thesis's 40 scores. This removes the effect of different cosine scales across theses.

   **Findings:**
   - The graph carries real signal: `graph_only_fastrp` gets about `2.8×` the Hit@1 of `popularity` (`0.218` vs `0.079`).
   - Dense text matching is the strongest single signal. Compressing to `128` PCA dims or mixing in random projection and multi-hop smoothing (`hybrid_fastrp_*`) blurs exact semantic matches, so the hybrids alone do not beat `text_only_qwen3`.
   - `SIMILAR_THESIS` edges help FastRP on every metric (`hybrid_fastrp_full` > `hybrid_fastrp_no_sim_thesis`).
   - The **ensemble** ties Qwen3 on Hit@1 / MRR (differences of `0.003` / `0.001`, well within fold std) and is better on Hit@3, Hit@5, MAP, AUC-ROC (`+0.052`) and pooled PR-AUC (`+0.157`). It also has lower variance on Hit@3 / Hit@5.
   - **Used in production:** `recommender.py` follows the same idea. It computes a semantic composite (topic alignment, seed-thesis hits, offered titles, lab similarity) and a FastRP similarity, z-scores both across candidate lecturers, and blends them `0.80 / 0.20`.

   **Caveats:**
   - This benchmark covers **supervisor recommendation only**; research-gap detection is evaluated separately in **Step 9** below (see also [`docs/research_gap_detection.md`](docs/research_gap_detection.md)).
   - The benchmark's text baseline is a Qwen3 lecturer-centroid score. The production recommender adds seed-thesis voting, full-text matching, and offered-title evidence, so its numbers will not match the table exactly.
   - Re-run after any graph or parameter change: `.\venv\Scripts\python.exe scripts\evaluate_fastrp.py`.

9. **Backfill Thesis Years & Evaluate Research Gap Detection (`scripts/backfill_thesis_years.py`, `scripts/evaluate_gaps.py`)**

   Tests whether graph embeddings and topology can predict **future unexplored research intersections** (structural holes) before they happen.

   **Temporal protocol (leak-free backtest):**
   1. `scripts/backfill_thesis_years.py` backfills `year` and `date` onto all `1,038` Neo4j `Thesis` nodes (`677` theses in `<= 2024`, `361` theses in `>= 2025`).
   2. `scripts/evaluate_gaps.py` projects the training subgraph strictly using `t.year <= 2024` (hiding all `2025–2026` theses and their `SUPERVISED`/`HAS_TOPIC` edges; note that `EXPERT_IN`, `OFFERS_RESEARCH`, and `SIMILAR_TOPIC` come from static faculty/topic snapshots).
   3. From `512` active topics (`>= 2` theses in `<= 2024`), it builds all **zero-co-occurrence topic pairs** not yet seen together and removes synonyms (`SIMILAR_TOPIC` edges or `qwen3_similarity >= 0.70`).
   4. Ground truth checks which of those `127,797` candidate pairs co-occurred for the **first time** on a thesis in `2025–2026` (`222` emerging positives, `0.1737%` base rate).

   **Results (`gap_evaluation_results.csv`, top predictions in `gap_top_predictions.csv`):**

   | Method | AUC-ROC | PR-AUC | P@10 | P@25 | P@50 | P@100 | Hits@100 (of 222) | Recall@100 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `random` | 0.5326 | 0.0019 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0000 |
   | `popularity_product` | 0.6968 | 0.0040 | 0.00 | 0.00 | 0.00 | 0.01 | 1 | 0.0045 |
   | `text_only_qwen3` | 0.5724 | 0.0029 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.0000 |
   | `graph_only_fastrp` | 0.6238 | 0.0058 | 0.00 | 0.04 | 0.02 | 0.02 | 2 | 0.0090 |
   | `common_neighbors` | 0.6969 | **0.0243** | **0.30** | **0.12** | **0.06** | **0.06** | **6** | **0.0270** |
   | `hybrid_fastrp` | 0.8417 | 0.0142 | 0.10 | 0.08 | 0.04 | 0.04 | 4 | 0.0180 |
   | `ensemble_50_qwen3_50_fastrp` | 0.7606 | 0.0100 | 0.10 | 0.04 | 0.02 | 0.03 | 3 | 0.0135 |
   | `ensemble_20_qwen3_80_fastrp` | 0.8239 | 0.0134 | 0.10 | 0.04 | 0.04 | 0.02 | 2 | 0.0090 |
   | **`blend_cn_plus_hybrid_fastrp`** | **0.8558** | 0.0236 | **0.30** | **0.12** | **0.06** | 0.05 | 5 | 0.0225 |

   **Analysis & Key Takeaways:**
   - **Why `SYNONYM_SIM_THRESHOLD = 0.70` mattered:** At an earlier `0.82` cutoff, cross-lingual Indonesian/English pairs (e.g., `Saham` ↔ `Stock Price` at `0.7882`) slipped past the filter, got high FastRP scores from shared neighborhoods, and flooded the top ranks with `P@10 = 0.00`. Tightening the cutoff to `0.70` cleared out bilingual duplicates while keeping genuine cross-method pairs (such as `Gated Recurrent Unit` ↔ `long short-term memory` at `0.6694`, which materialized in 2025–2026).
   - **Graph topology is essential where text fails:** Pure `text_only_qwen3` collapses to `0.5724` AUC-ROC and `0` hits in the top 100, whereas `hybrid_fastrp` reaches `0.8417` AUC-ROC (`4` hits) and `common_neighbors` achieves `P@10 = 0.30` (`3/10` materialized).
   - **`blend_cn_plus_hybrid_fastrp` (`0.50 × z(CN) + 0.50 × z(Hybrid FastRP)`) wins overall:** Combines local triadic closure (`P@10 = 0.30`, `PR-AUC = 0.0236`, ~`13.6×` the `0.001737` base rate) with global FastRP neighborhood structure (`AUC-ROC = 0.8558`), surfacing concrete realized bridges in `gap_top_predictions.csv` (`Gated Recurrent Unit` + `long short-term memory`, `Gated Recurrent Unit` + `Investment` / `Investasi`).
   - **Used in production:** `explore_research_gaps()` in `src/recommender.py` applies this same logic (Neo4j FastRP bridge similarity + `common_neighbors` + query alignment, with `>= 0.70` synonym filtering) under `structural_hole_pairs`. *(Remaining bilingual topic equivalents below `0.70` similarity, e.g., `Dengue Hemorrhagic Fever` vs. `Demam Berdarah Dengue`, are noted in [`docs/research_gap_detection.md`](docs/research_gap_detection.md).)*

---

## 7. Big Picture: Complementary Strengths & Evaluation Scope

- **Two complementary engines proven across both benchmarks:**
  - **Supervisor Recommendation (Step 8):** **Dense Qwen3 text (`80%`)** drives exact semantic matching, while **FastRP (`20%`)** boosts top-3/top-5 recall (`86.0% Hit@5`) and global score discrimination (`0.9189 AUC-ROC`).
  - **Research Gap Detection (Step 9):** **Qwen3 text alone fails (`0.5724 AUC-ROC`, `0` top-100 hits)**, whereas **Graph structure (`Common Neighbors + Hybrid FastRP`)** achieves **`0.8558 AUC-ROC`**, **`0.0236 PR-AUC` (`13.6×` base rate)**, and **`30% Precision@10`**.
- **Scope note (Retrieval/Graph vs. Chatbot Generation):** Steps 8 and 9 quantitatively evaluate the **Neo4j + FastRP + Vector retrieval and ranking core**. Evaluating the downstream **LLM chat text** (e.g., an automated citation-faithfulness or novelty rubric over LangGraph replies) is optional future work—see [`docs/research_gap_detection.md`](docs/research_gap_detection.md).
