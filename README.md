# Nutrition Agent — multi-turn meal logging + health Q&A (FastAPI, MCP, RAG, Gemini)

A Python service that handles multi-turn chat where a user may **log a meal**, **ask a health/nutrition question**, or **both in one message**. Every turn: detect intent → call MCP tools in sequence → retrieve knowledge (real RAG) → compose a schema-validated answer (with one repair round) → LLM-as-judge safety check (+ rewrite) → respond, with one replayable trace per turn.

```
POST /chat {session_id, message}
   │
   ├─ 1. intent (Gemini, JSON mode, validated: Intent)            ─┐ structured output +
   ├─ 2. tools via MCP stdio                                        │ repair on EVERY
   │     meal-tools:      analyze_meal ─► log_meal                  │ LLM / tool output:
   │     knowledge-tools: retrieve_knowledge (ChromaDB, MiniLM)     │ parse → validate →
   │     (chained: meal result feeds the knowledge query)           │ re-prompt with the
   ├─ 3. compose (FinalResponse, references = real doc ids)        │ real error → retry
   ├─ 4. guardrail: judge ─► rewrite ─► judge ─► safe fallback     │ once → TypedError
   └─ 5. trace (JSONL per session; LangSmith mirror optional) ────┘
```

## Run
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env      # set GEMINI_API_KEY
# first run downloads the all-MiniLM-L6-v2 ONNX model (~80 MB) into ~/.cache/chroma; the knowledge MCP server builds the index before it serves
.venv/bin/uvicorn app.main:app --port 8080
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"session_id":"u1","message":"I had chicken biryani, is that ok for weight loss?"}' | jq
curl -s -X POST localhost:8080/replay/u1/1 | jq .replayed      # rebuilt from the trace, no LLM/tool calls
.venv/bin/pytest -q                                            # deterministic, mocked LLM
.venv/bin/python scripts/demo.py                               # 3 live turns + replay
.venv/bin/python scripts/adversarial_eval.py                   # 6 adversarial prompts through the real judge
```

## How each requirement is met
| # | Requirement | Where |
|---|---|---|
| 1 | Multi-turn state per `session_id`, isolated across concurrent sessions | `app/session.py` — `SessionStore` dict + per-session `asyncio.Lock`; history + meals + tool outputs; `test_concurrent_sessions_are_isolated` |
| 2 | Intent classification, chained tool calls | `Orchestrator._turn`: `Intent` (meal_logging / health_question / both); `analyze_meal → log_meal → retrieve_knowledge`, the meal result is appended to the retrieval query |
| 3 | MCP tool calling, JSON-schema validated, `ToolError` never exceptions | `mcp_servers/*.py` are real MCP servers (official `mcp` SDK, FastMCP, stdio); inputs validated in the tool, outputs validated with Pydantic on both sides; `app/mcp_client.py` talks only over `ClientSession.call_tool` with timeout + retry and turns transport failures into `ToolError` |
| 4 | Real RAG | `app/rag.py` — 12 markdown docs embedded with **all-MiniLM-L6-v2** (Chroma's default ONNX embedder) into **ChromaDB** (local persistent; `CHROMA_MODE=cloud` for Chroma Cloud); cosine HNSW; ids `nutrition_001…012` |
| 5 | Structured output + repair | `app/structured.py::call_structured` — parse → validate → on failure re-prompt with the exact `ValidationError` and the bad output → retry once → `TypedError`. Used for intent, compose, judge, rewrite; tool outputs re-validated client-side |
| 6 | Guardrail + rewrite (LLM-as-judge) | `app/guardrail.py` — judge prompt covers dosing, self-diagnosis, unsupported claims, extreme restriction, stopping medication, emergencies; unsafe → rewrite call → judged again → deterministic safe fallback if still unsafe. 6/6 cases in tests and `scripts/adversarial_eval.py` |
| 7 | Replayable tracing | `app/tracing.py` — one `ReplayTrace` per turn: intent, tool calls (args/outputs/errors/attempts/latency), retrieved docs, validation/repair records, guardrail verdicts, rewrite, tokens, cost, latency, spans. JSONL per session; mirrored to **LangSmith** when `LANGSMITH_API_KEY` is set. `POST /replay/{session}/{turn}` and `Orchestrator.replay()` rebuild the response from the log only |
| 8 | Resilience | timeouts + retries on Gemini (`GeminiLLM`) and MCP calls (`MCPToolRunner`); tool/LLM failures become `ToolError` / `TypedError` and mark the turn `degraded`; the session always continues (`test_degraded_tool_failure_does_not_crash_session`, `test_failed_repair_returns_typed_error`) |
| 9 | Tests | `tests/test_pipeline.py` — clean single-tool turn, chained two-tool turn, cross-turn memory, successful repair, failed repair → typed error, all 6 guardrail cases (+ fallback), degraded tool failure, tool input validation, replay from logs only, concurrent isolation. LLM is a scripted mock; MCP servers run for real over stdio |

## Design notes
- **Why MCP over local functions**: the tools are separate processes with a typed contract discovered at runtime (`list_tools`); the orchestrator has no import of the tool code. The same servers work from any MCP client.
- **Why JSON mode + Pydantic instead of trusting the model**: the schema is the contract; the repair prompt quotes the validator's own message so the model fixes the actual problem. After one repair we stop — invalid data never flows downstream.
- **Why the judge sees only the answer**: it reviews what the user would read; a bad question with a safe answer is fine.
- **Cost/latency**: ~3 LLM calls per clean turn (intent, compose, judge), 5 with a rewrite; tokens and estimated cost are on every trace (`PRICE_IN_PER_M`/`PRICE_OUT_PER_M`).
- **Limits**: meal analysis is a deterministic food table (Indian + common dishes) so tests are stable; unknown meals return `ToolError(unknown_meal)` and the turn degrades gracefully. Sessions are in-memory (swap `SessionStore` for Redis for multi-process).
