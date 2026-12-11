"""FastAPI service. POST /chat drives one turn; /replay rebuilds a turn from
its trace without any LLM or tool call."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from .llm import GeminiLLM  # noqa: E402
from .mcp_client import MCPToolRunner  # noqa: E402
from .orchestrator import Orchestrator  # noqa: E402
from .schemas import ChatRequest, ChatResponse  # noqa: E402
from .session import SessionStore  # noqa: E402
from .tracing import TraceStore  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("nutrition-agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm = GeminiLLM()
    tools = MCPToolRunner(cwd=str(Path(__file__).resolve().parents[1]))
    for server in ("meal", "knowledge"):
        try:
            logger.info("MCP %s tools: %s", server, await tools.list_tools(server))
        except Exception as e:  # noqa: BLE001 - a dead tool server degrades turns; it must not stop the API from starting
            logger.error("MCP server '%s' unavailable at start-up (%s); its tools will retry per call", server, e)
    app.state.orchestrator = Orchestrator(llm, tools, SessionStore(), TraceStore())
    yield
    await tools.close()
    await llm.aclose()


app = FastAPI(title="Nutrition Agent", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    orch: Orchestrator = app.state.orchestrator
    return {"status": "ok", "sessions": len(orch.sessions), "model": os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    orch: Orchestrator = app.state.orchestrator
    return await orch.chat(req.session_id, req.message)


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    orch: Orchestrator = app.state.orchestrator
    s = orch.sessions.get(session_id)
    if s is None:
        raise HTTPException(404, "unknown session")
    return s.snapshot()


@app.get("/traces/{session_id}")
async def get_traces(session_id: str):
    orch: Orchestrator = app.state.orchestrator
    return [t.model_dump() for t in orch.traces.list(session_id)]


@app.post("/replay/{session_id}/{turn_id}", response_model=ChatResponse)
async def replay(session_id: str, turn_id: int):
    orch: Orchestrator = app.state.orchestrator
    out = orch.replay(session_id, turn_id)
    if out is None:
        raise HTTPException(404, "no trace for that session/turn")
    return out
