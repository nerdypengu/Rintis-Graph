"""Test client for Rintis-Graph MCP server (supports both stdio and streamable-http URLs)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXE = ROOT_DIR / "venv" / "Scripts" / "python.exe"
SERVER_SCRIPT = ROOT_DIR / "src" / "mcp_server.py"


async def run_session(session: ClientSession, query: str) -> None:
    await session.initialize()
    tools = await session.list_tools()
    print("Available MCP tools:", [t.name for t in tools.tools])

    print(f"\n--- Testing recommend_lecturers(query='{query}') ---")
    rec = await session.call_tool(
        "recommend_lecturers",
        arguments={"query_text": query, "top_k": 3},
    )
    print(rec.content[0].text[:1200])

    print(f"\n--- Testing find_related_theses(query='{query}') ---")
    theses = await session.call_tool(
        "find_related_theses",
        arguments={"query_text": query, "top_k": 2},
    )
    print(theses.content[0].text[:1000])


async def run_test(query: str, url: str | None) -> None:
    if url:
        async with streamable_http_client(url) as (read, write):
            async with ClientSession(read, write) as session:
                await run_session(session, query)
    else:
        server_params = StdioServerParameters(
            command=str(PYTHON_EXE),
            args=[str(SERVER_SCRIPT)],
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await run_session(session, query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Rintis-Graph MCP server.")
    parser.add_argument("query", nargs="*", default=["machine", "learning", "for", "IoT", "security"])
    parser.add_argument("--url", help="Remote Streamable HTTP MCP URL (e.g. https://.../mcp)")
    args = parser.parse_args()
    asyncio.run(run_test(" ".join(args.query), args.url))


if __name__ == "__main__":
    main()
