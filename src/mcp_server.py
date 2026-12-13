"""MCP Server exposing Rintis-Graph Neo4j + FastRP thesis & lecturer tools."""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recommender import RintisRecommender

mcp = MCPServer("rintis-graph")
_recommender: RintisRecommender | None = None


def get_recommender() -> RintisRecommender:
    """Lazy-initialize the shared Neo4j + Ollama recommender."""
    global _recommender
    if _recommender is None:
        _recommender = RintisRecommender()
        atexit.register(_recommender.close)
    return _recommender


@mcp.tool()
def recommend_lecturers(
    query_text: str,
    lab_filter: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Recommend ITS Information Systems lecturers for a student's thesis idea or abstract.

    Uses a hybrid of Qwen3 semantic vector search and Neo4j FastRP graph embeddings
    so lecturers without explicit research_topics are still matched via supervised theses.
    """
    return get_recommender().recommend_lecturers(
        query_text=query_text,
        lab_filter=lab_filter,
        top_k=top_k,
    )


@mcp.tool()
def find_related_theses(
    query_text: str,
    lecturer_name: str | None = None,
    lab_name: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Find past final theses semantically related to a topic, idea, or abstract."""
    return get_recommender().find_related_theses(
        query_text=query_text,
        lecturer_name=lecturer_name,
        lab_name=lab_name,
        top_k=top_k,
    )


@mcp.tool()
def explore_research_gaps(
    topic_or_abstract: str,
    lab_name: str | None = None,
    top_k_theses: int = 8,
) -> dict[str, Any]:
    """Gather related theses, matching lab focuses, and under-explored topics for idea generation."""
    return get_recommender().explore_research_gaps(
        topic_or_abstract=topic_or_abstract,
        lab_name=lab_name,
        top_k_theses=top_k_theses,
    )


@mcp.tool()
def get_department_overview(lab_name: str | None = None) -> list[dict[str, Any]]:
    """List Information Systems labs (or a specific lab via lab_name), their focus areas, thesis counts, and lecturers."""
    return get_recommender().get_department_overview(lab_name=lab_name)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport == "streamable-http":
        host = os.getenv("MCP_HOST", "0.0.0.0")
        port = int(os.getenv("MCP_PORT", "8000"))
        path = os.getenv("MCP_PATH", "/mcp")
        mcp.run(
            transport="streamable-http",
            host=host,
            port=port,
            streamable_http_path=path,
            stateless_http=True,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            ),
        )
    else:
        mcp.run()
