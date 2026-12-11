"""A deliberately misbehaving MCP server for failure-mode tests: it hangs,
crashes, raises, and returns malformed payloads. It also mimics the meal and
knowledge tool names so the orchestrator can be pointed at it.
Run: python -m tests.fake_servers.flaky_server"""
from __future__ import annotations

import asyncio
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("flaky-tools")


@mcp.tool()
def pid() -> dict:
    return {"pid": os.getpid()}


@mcp.tool()
async def slow(seconds: float) -> dict:
    await asyncio.sleep(seconds)
    return {"slept": seconds}


@mcp.tool()
def crash() -> dict:
    os._exit(3)                                   # the process dies mid-request


@mcp.tool()
def raises() -> dict:
    raise RuntimeError("boom inside the tool")


@mcp.tool()
def bad_tool_error() -> dict:
    return {"error": "ToolError"}                 # claims to be a ToolError but misses code/message


@mcp.tool()
def not_object() -> list:
    return [1, 2, 3]


# --- look-alikes of the real tools, returning schema-violating output -------
@mcp.tool()
def analyze_meal(meal_text: str) -> dict:
    return {"meal_name": "mystery", "estimated_calories": -5}


@mcp.tool()
def log_meal(session_id: str, meal_analysis: dict) -> dict:
    return {"logged": True, "meal_id": "x-1", "total_meals": 1}


@mcp.tool()
def retrieve_knowledge(query: str, top_k: int = 3) -> dict:
    return {"query": query, "documents": "definitely-not-a-list"}


if __name__ == "__main__":
    mcp.run(transport="stdio")
