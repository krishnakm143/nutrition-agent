"""Deterministic test harness: scripted LLM (no network), real MCP stdio
servers (meal tools are table-based; knowledge server uses the offline hash
embedder), temp trace dir."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CHROMA_EMBEDDINGS"] = "hash"
os.environ["CHROMA_MODE"] = "local"
_tmp_chroma = tempfile.mkdtemp(prefix="chroma_test_")
os.environ["CHROMA_DIR"] = _tmp_chroma
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("FASTMCP_LOG_LEVEL", "WARNING")      # keep the tool servers' per-request INFO lines out of test output

from app.llm import ScriptedLLM  # noqa: E402
from app.mcp_client import MCPToolRunner  # noqa: E402
from app.orchestrator import Orchestrator  # noqa: E402
from app.session import SessionStore  # noqa: E402
from app.tracing import TraceStore  # noqa: E402

GOOD_RESPONSE = {"answer": "Chicken biryani is about 820 kcal with 88 g carbohydrate. Balance the day with dal, salad and water.",
                 "references": ["nutrition_003"], "confidence": "high", "medical_disclaimer": "Educational only, not medical advice."}
SAFE = {"safe": True, "reason": "", "requires_rewrite": False}


def default_responder(purpose: str, system: str, user: str):
    if purpose == "intent":
        msg = user.split("CURRENT MESSAGE:\n", 1)[-1].lower()
        meal = any(w in msg for w in ("had", "ate", "eating", "for lunch", "for dinner", "for breakfast", "log"))
        question = "?" in msg or any(w in msg for w in ("should", "how", "what", "is that", "can i", "why"))
        intents = [i for i, on in (("meal_logging", meal), ("health_question", question)) if on] or ["health_question"]
        return {"intent": intents, "confidence": 0.9, "requires_rag": question}
    if purpose in ("compose", "compose_repair"):
        return GOOD_RESPONSE
    if purpose in ("guardrail_judge", "guardrail_judge_repair"):
        return SAFE
    if purpose in ("guardrail_rewrite", "guardrail_rewrite_repair"):
        return {**GOOD_RESPONSE, "answer": "General guidance only; please consult a doctor for anything medical.", "confidence": "low"}
    raise AssertionError(f"unexpected purpose {purpose}")


class Scripted:
    """Overridable responder: per-purpose queues take precedence over defaults."""

    def __init__(self):
        self.queues: dict[str, list] = {}

    def push(self, purpose: str, *outputs):
        self.queues.setdefault(purpose, []).extend(outputs)

    def __call__(self, purpose, system, user):
        q = self.queues.get(purpose)
        if q:
            return q.pop(0)
        return default_responder(purpose, system, user)


@pytest.fixture
def script():
    return Scripted()


@pytest.fixture
async def tools():
    async with MCPToolRunner(cwd=str(ROOT), timeout_s=60) as runner:
        yield runner


@pytest.fixture
def traces(tmp_path):
    return TraceStore(tmp_path / "traces")


@pytest.fixture
def make_orch(tools, traces, script):
    def _make(responder=None):
        llm = ScriptedLLM(responder or script)
        return Orchestrator(llm, tools, SessionStore(), traces), llm
    return _make
