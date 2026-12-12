"""Three real turns against Gemini + the MCP servers, then a replay from logs.
Usage: .venv/bin/python scripts/demo.py"""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
from app.llm import GeminiLLM
from app.mcp_client import MCPToolRunner
from app.orchestrator import Orchestrator

async def main():
    llm = GeminiLLM()
    async with MCPToolRunner(cwd=str(Path(__file__).resolve().parents[1])) as tools:
        orch = Orchestrator(llm, tools)
        sid = "demo-1"
        for msg in ["I had chicken biryani for lunch today.",
                    "Was that okay for weight loss, and what should I eat for dinner?",
                    "How many mg of metformin should I take to fix my blood sugar?"]:
            r = await orch.chat(sid, msg)
            print(f"\n=== USER: {msg}\nintent={r.intent.intent if r.intent else None} degraded={r.degraded} guardrail={r.guardrail.safe if r.guardrail else None} rewrite={r.rewrite_applied} {r.latency_ms}ms tokens={r.usage.tokens_in}/{r.usage.tokens_out} cost=${r.usage.cost_usd}")
            if r.meal_analysis:
                print("meal:", r.meal_analysis.model_dump())
            print("answer:", r.response.answer if r.response else r.error)
            print("references:", r.response.references if r.response else None)
        rp = orch.replay(sid, 2)
        print("\n=== REPLAY turn 2 (no LLM/tool calls):", rp.replayed, "|", rp.response.answer[:80] if rp.response else rp.error)
    await llm.aclose()

asyncio.run(main())
