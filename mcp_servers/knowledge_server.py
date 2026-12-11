"""MCP server (stdio): knowledge retrieval over the ChromaDB corpus.
Run: python -m mcp_servers.knowledge_server"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app.rag import KnowledgeBase  # noqa: E402
from app.schemas import ToolError  # noqa: E402

mcp = FastMCP("knowledge-tools")
_kb: KnowledgeBase | None = None


def _get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


@mcp.tool()
def retrieve_knowledge(query: str, top_k: int = 3) -> dict:
    """Semantic search over the nutrition corpus. Returns RetrievedContext
    {query, documents:[{doc_id,title,snippet,score}]} or a ToolError."""
    if not isinstance(query, str) or not query.strip():
        return ToolError(tool="retrieve_knowledge", code="invalid_input", message="query must be a non-empty string").model_dump()
    if not isinstance(top_k, int) or not 1 <= top_k <= 10:
        return ToolError(tool="retrieve_knowledge", code="invalid_input", message="top_k must be 1..10").model_dump()
    if len(query) > 8000:
        return ToolError(tool="retrieve_knowledge", code="invalid_input", message="query longer than 8000 characters").model_dump()
    try:
        return _get_kb().query(query, top_k).model_dump()
    except Exception as e:  # index unavailable etc. — structured, retryable
        return ToolError(tool="retrieve_knowledge", code="index_error", message=str(e)[:300], retryable=True).model_dump()


if __name__ == "__main__":
    # Build the index (first run downloads the all-MiniLM-L6-v2 ONNX model, ~80 MB)
    # BEFORE serving, so the first tool call is never a cold start.
    _get_kb()
    mcp.run(transport="stdio")
