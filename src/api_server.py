"""FastAPI wrapper exposing interactive Swagger docs (/docs) alongside the /mcp endpoint."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_server import get_recommender, mcp

mcp_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False
    ),
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Run the MCP StreamableHTTP session manager alongside FastAPI."""
    async with mcp_app.router.lifespan_context(mcp_app):
        yield


app = FastAPI(
    title="Rintis-Graph MCP & Knowledge Graph API",
    version="1.0.0",
    description=(
        "Interactive documentation and test playground for the **Rintis-Graph** "
        "(ITS Information Systems Thesis Knowledge Graph).\n\n"
        "- **MCP Streamable HTTP endpoint:** `/mcp` (connect AI clients here)\n"
        "- **Interactive REST test endpoints:** `/api/*` (click **Try it out** below)\n"
        "- **Supported lab abbreviations:** `IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`"
    ),
    lifespan=lifespan,
)


class RecommendLecturersRequest(BaseModel):
    query_text: str = Field(
        ...,
        description="Student thesis idea, topic, or draft abstract (Indonesian or English).",
        examples=["explainable AI for healthcare diagnosis"],
    )
    lab_filter: str | None = Field(
        default=None,
        description="Optional lab filter: IKTI, MSI, RDIB, ADDI, SE, or full/partial lab name.",
        examples=["RDIB"],
    )
    top_k: int = Field(default=5, ge=1, le=40, description="Number of lecturers to return.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query_text": "explainable AI for healthcare diagnosis",
                    "lab_filter": None,
                    "top_k": 5,
                },
                {
                    "query_text": "machine learning for IoT network security",
                    "lab_filter": "IKTI",
                    "top_k": 5,
                },
                {
                    "query_text": "BISINDO",
                    "lab_filter": None,
                    "top_k": 3,
                },
            ]
        }
    }


class RelatedThesesRequest(BaseModel):
    query_text: str = Field(
        ...,
        description="Topic, keywords, or abstract to search for.",
        examples=["deteksi intrusi jaringan menggunakan machine learning"],
    )
    lecturer_name: str | None = Field(
        default=None,
        description="Optional lecturer name filter (partial match).",
        examples=[None],
    )
    lab_name: str | None = Field(
        default=None,
        description="Optional lab filter: IKTI, MSI, RDIB, ADDI, SE, or full/partial name.",
        examples=["IKTI"],
    )
    top_k: int = Field(default=5, ge=1, le=25, description="Number of theses to return.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query_text": "deteksi intrusi jaringan menggunakan machine learning",
                    "lecturer_name": None,
                    "lab_name": "IKTI",
                    "top_k": 5,
                }
            ]
        }
    }


class ResearchGapsRequest(BaseModel):
    topic_or_abstract: str = Field(
        ...,
        description="Research area or draft abstract for brainstorming new thesis angles.",
        examples=["supply chain optimization with system dynamics"],
    )
    lab_name: str | None = Field(
        default=None,
        description="Optional lab filter: IKTI, MSI, RDIB, ADDI, SE, or full/partial name.",
        examples=["SE"],
    )
    top_k_theses: int = Field(default=8, ge=1, le=20, description="Number of existing theses to inspect.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "topic_or_abstract": "supply chain optimization with system dynamics",
                    "lab_name": "SE",
                    "top_k_theses": 5,
                }
            ]
        }
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root browser visits to Swagger UI."""
    return RedirectResponse(url="/docs")


@app.get("/api/health", tags=["Health"])
def health() -> dict[str, Any]:
    """Verify Neo4j and Ollama connectivity."""
    rec = get_recommender()
    with rec.driver.session() as session:
        node_count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    return {"status": "ok", "neo4j_nodes": node_count, "mcp_endpoint": "/mcp"}


@app.post(
    "/api/recommend-lecturers",
    tags=["MCP Tools (Test Playground)"],
    summary="Recommend lecturers (supports lab_filter)",
    description=(
        "REST mirror of the `recommend_lecturers` MCP tool.\n\n"
        "- Use `lab_filter` to restrict results to one lab (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).\n"
        "- Leave `lab_filter` as `null` to search across all 40 lecturers."
    ),
)
def api_recommend_lecturers(body: RecommendLecturersRequest) -> dict[str, Any]:
    """REST mirror of the `recommend_lecturers` MCP tool."""
    return get_recommender().recommend_lecturers(
        query_text=body.query_text,
        lab_filter=body.lab_filter,
        top_k=body.top_k,
    )


@app.post(
    "/api/related-theses",
    tags=["MCP Tools (Test Playground)"],
    summary="Find related theses (supports lecturer_name & lab_name filters)",
    description=(
        "REST mirror of the `find_related_theses` MCP tool.\n\n"
        "- Filter by `lab_name` (`IKTI`, `MSI`, `RDIB`, `ADDI`, `SE`, or full/partial name).\n"
        "- Filter by `lecturer_name` (partial match, e.g. `Bambang`, `Retno`, `Erma`).\n"
        "- Combine both or leave both `null` for global semantic search."
    ),
)
def api_find_related_theses(body: RelatedThesesRequest) -> list[dict[str, Any]]:
    """REST mirror of the `find_related_theses` MCP tool."""
    return get_recommender().find_related_theses(
        query_text=body.query_text,
        lecturer_name=body.lecturer_name,
        lab_name=body.lab_name,
        top_k=body.top_k,
    )


@app.post(
    "/api/research-gaps",
    tags=["MCP Tools (Test Playground)"],
    summary="Explore research gaps & offered titles (supports lab_name filter)",
    description=(
        "REST mirror of the `explore_research_gaps` MCP tool.\n\n"
        "- Scopes `existing_related_theses` and `matching_offered_titles` to `lab_name` when provided.\n"
        "- Also returns `matching_labs`, `semantically_related_topics`, and `underexplored_topics_in_area`."
    ),
)
def api_explore_research_gaps(body: ResearchGapsRequest) -> dict[str, Any]:
    """REST mirror of the `explore_research_gaps` MCP tool."""
    return get_recommender().explore_research_gaps(
        topic_or_abstract=body.topic_or_abstract,
        lab_name=body.lab_name,
        top_k_theses=body.top_k_theses,
    )


@app.get("/api/department-overview", tags=["MCP Tools (Test Playground)"])
def api_department_overview() -> list[dict[str, Any]]:
    """REST mirror of the `get_department_overview` MCP tool."""
    return get_recommender().get_department_overview()


# Mount MCP Streamable HTTP at /mcp
app.mount("/", mcp_app)
