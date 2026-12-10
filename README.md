# Rintis-Graph MCP Server

An MCP (Model Context Protocol) server backed by a **Neo4j Knowledge Graph**, **FastRP graph embeddings**, and **Qwen3 (`qwen3-embedding:4b`)** semantic search for ITS Information Systems final theses, labs, lecturers, and offered research topics.

## Project Structure
- `src/` — MCP & REST runtime (`config.py`, `recommender.py`, `mcp_server.py`, `api_server.py`, `test_mcp_client.py`)
- `backend/` — Unified FastAPI backend (JWT auth, PostgreSQL persistence, Redis context cache, in-process LangGraph orchestrator)
- `scripts/` — Reproducible dataset & Neo4j/FastRP build/evaluation pipeline (`resolve_entities.py` → `build_graph.py` → `train_fastrp.py` → `evaluate_fastrp.py`)
- `Dataset/` — Raw and resolved datasets + cached embeddings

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
  - `lab_name` (`string | null`, default `null`): Scope related theses and offered titles to a specific lab (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).
  - `top_k_theses` (`int`, default `8`): Number of existing related theses to include.
- **Returns:**
  - `matching_labs`: Top-3 matching labs and their `lab_focus`.
  - `matching_offered_titles`: Relevant active research proposals from lecturers (`title`, `topic`, `note`, `lecturer`, `ta_pkm`, `tesis`, `similarity`).
  - `existing_related_theses`: Related past theses with `abstract_snippet`.
  - `semantically_related_topics` & `underexplored_topics_in_area`: Topics with `<= 2` existing theses.

---

### `get_department_overview`
Lists all 5 Information Systems labs, their focus areas, thesis counts, and active lecturers with their `research_topics`.

- **Parameters:** None
- **Lab Abbreviations Supported Across Tools:**
  - `IKTI` — `Infrastruktur dan Keamanan Teknologi Informasi`
  - `MSI` — `Manajemen Sistem Informasi`
  - `RDIB` — `Rekayasa Data dan Inteligensi Bisnis`
  - `ADDI` — `Akuisisi Data dan Diseminasi Informasi`
  - `SE` — `Sistem Enterprise`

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
# Start / rebuild all services (neo4j, mcp, cloudflared, postgres, redis, backend, cloudflared-backend)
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
   - Assigns relationship weights (`EXPERT_IN=2.5`, `OFFERS_RESEARCH=2.2`, `SUPERVISED=1.2/0.8`, `HAS_TOPIC=1.0`, `SIMILAR_TOPIC`/`SIMILAR_THESIS`=cosine score, `AFFILIATED_WITH=0.3`).
   - Projects the undirected graph in Neo4j GDS (`5,684` nodes, `28,276` relationships) and runs `gds.fastRP.write` (`embedding_dimension=512`, `feature_properties=['text_pca']`, `property_ratio=0.7`, `iteration_weights=[0.0, 1.0, 0.7, 0.3]`).

8. **Evaluate FastRP (`scripts/evaluate_fastrp.py`)**
   - Evaluates link prediction on `207` held-out theses (20%, `SUPERVISED` edges hidden) against all `40` lecturers and exports `fastrp_evaluation_results.csv`:
     - **AUC-ROC:** `0.9034` | **PR-AUC:** `0.3719` | **Hit@1:** `0.5169` (`107/207`) | **Hit@3:** `0.7440` (`154/207`) | **Hit@5:** `0.8213` (`170/207`) | **MRR:** `0.6508`.
