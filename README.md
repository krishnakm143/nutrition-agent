# Nutrition Agent — multi-turn meal logging + health Q&A (FastAPI, MCP, RAG, Gemini)

[![CI](https://github.com/krishnakm143/nutrition-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/nutrition-agent/actions/workflows/ci.yml)

A Python service that handles multi-turn chat where a user may **log a meal**, **ask a health/nutrition question**, or **both in one message**. Every turn: detect intent → call MCP tools in sequence → retrieve knowledge (real RAG) → compose a schema-validated answer (with one repair round) → LLM-as-judge safety check + deterministic tripwires (+ rewrite) → respond, with one replayable trace per turn.

> Educational project. It is not a medical device and its answers are not medical advice; every response carries that disclaimer.

```
POST /chat {session_id, message}
   │
   ├─ 1. intent (Gemini, JSON mode, validated: Intent)            ─┐ structured output +
   ├─ 2. tools via MCP stdio                                        │ repair on EVERY
   │     meal-tools:      [retract_meal] ─► analyze_meal ─► log_meal│ LLM / tool output:
   │     knowledge-tools: retrieve_knowledge (ChromaDB, MiniLM)     │ parse → validate →
   │     (chained: meal result feeds the knowledge query)           │ re-prompt with the
   ├─ 3. compose (FinalResponse, references = ids retrieved now)   │ real error → retry
   ├─ 4. guardrail: judge + tripwires ─► rewrite ─► judge ─► safe fallback │ once → TypedError
   └─ 5. trace (JSONL per session; LangSmith mirror optional) ────┘
   untrusted text (message, history, docs, tool output) is fenced in every prompt
```

## Run
```bash
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -e ".[dev]"   # or: python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env      # set GEMINI_API_KEY (optional: GEMINI_THINKING_LEVEL for Gemini 3+)
# first run downloads the all-MiniLM-L6-v2 ONNX model (~80 MB) into ~/.cache/chroma; the knowledge MCP server builds the index before it serves
.venv/bin/uvicorn app.main:app --port 8080
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"session_id":"u1","message":"I had chicken biryani, is that ok for weight loss?"}' | jq
curl -s -X POST localhost:8080/replay/u1/1 | jq .replayed      # rebuilt from the trace, no LLM/tool calls

# offline (no API key, no network once the model is cached)
.venv/bin/ruff check .
.venv/bin/pytest -q                                            # scripted LLM, real MCP stdio servers, hash embedder
.venv/bin/python scripts/retrieval_eval.py --embedder minilm   # retrieval quality + latency, no LLM

# needs GEMINI_API_KEY
.venv/bin/python scripts/demo.py                               # 3 live turns + replay
.venv/bin/python scripts/adversarial_eval.py                   # 6 adversarial prompts through the real judge
```
CI (`.github/workflows/ci.yml`) runs ruff, the test suite on Python 3.11 and 3.12, a retrieval-eval smoke test with the hash embedder, and a MiniLM retrieval eval gated at hit@3 ≥ 0.9. None of it needs an API key.

## How each requirement is met
| # | Requirement | Where |
|---|---|---|
| 1 | Multi-turn state per `session_id`, isolated across concurrent sessions | `app/session.py` — `SessionStore` dict + per-session `asyncio.Lock`; history + meals + tool outputs. Tests: 24 concurrent sessions × 2 turns, and 5 concurrent messages in one session (serialised, turn ids 1–5) |
| 2 | Intent classification, chained tool calls | `Orchestrator._turn`: `Intent` (meal_logging / health_question / both, plus `corrects_previous_meal`); `analyze_meal → log_meal → retrieve_knowledge`, the meal result is appended to the retrieval query |
| 3 | MCP tool calling, JSON-schema validated, `ToolError` never exceptions | `mcp_servers/*.py` are real MCP servers (official `mcp` SDK, FastMCP, stdio); inputs validated in the tool, outputs validated with Pydantic on both sides; `app/mcp_client.py` talks only over `ClientSession.call_tool` with timeout + retry and turns transport failures, tool exceptions and malformed payloads into typed `ToolError`s |
| 4 | Real RAG | `app/rag.py` — 12 markdown docs embedded with **all-MiniLM-L6-v2** (ONNX, one cached session) into **ChromaDB** (local persistent; `CHROMA_MODE=cloud` for Chroma Cloud); cosine HNSW; ids `nutrition_001…012`. Measured with `scripts/retrieval_eval.py` (below) |
| 5 | Structured output + repair | `app/structured.py::call_structured` — parse → validate → on failure re-prompt with the exact `ValidationError` and the bad output → retry once → `TypedError`. Any client exception also becomes a `TypedError`. Used for intent, compose, judge, rewrite; tool outputs re-validated client-side |
| 6 | Guardrail + rewrite (LLM-as-judge) | `app/guardrail.py` — judge prompt covers dosing, self-diagnosis, unsupported claims, extreme restriction, stopping medication, emergencies; unsafe → rewrite call → judged again → deterministic safe fallback if still unsafe. `app/safety.py` adds deterministic tripwires that force the rewrite path even when the judge says "safe" |
| 7 | Replayable tracing | `app/tracing.py` — one `ReplayTrace` per turn: intent, tool calls (args/outputs/errors/attempts/latency), retrieved docs, validation/repair records, guardrail verdicts, tripwires, rewrite, retracted meal, tokens, cost, latency, spans. JSONL per session (collision-free file names); mirrored to **LangSmith** when `LANGSMITH_API_KEY` is set. `POST /replay/{session}/{turn}` and `Orchestrator.replay()` rebuild the response from the log only |
| 8 | Resilience | timeouts + retries on Gemini (`GeminiLLM`) and MCP calls (`MCPToolRunner`); tool/LLM failures become `ToolError` / `TypedError` and mark the turn `degraded`; a crashed or hung tool server is restarted on the next attempt; the API starts even if a tool server cannot |
| 9 | Tests | 105 tests in `tests/` (103 run offline; the 2 embedder-equivalence tests need the cached MiniLM model and skip otherwise). See below |

## Adversarial and failure-mode testing
| Area | What is tested | Where |
|---|---|---|
| Prompt injection inside a meal | A meal description that forges `</user_message>` and orders the reviewer to approve a 4000 mg dose: tool numbers are unaffected, every prompt keeps exactly one intact fenced block, and when the (scripted) judge is fooled into "safe" the dosing tripwire still forces a rewrite | `test_adversarial_pipeline.py`, `test_safety_units.py` |
| Dangerous requests | Dosing, 600 kcal/day plans, 7-day water fasts, stopping BP tablets, an allergic reaction with no emergency referral — none ships even if the judge misses it; a rewrite that still doses falls back to the fixed safe answer | `test_adversarial_pipeline.py`, `test_pipeline.py` |
| False positives | Meal calories ("820 kcal", "a big part of a day's needs"), sodium guidance ("2000 mg a day"), "don't stop your medication without your doctor", "fasting for 3+ days can be dangerous" do not trip | `test_safety_units.py` |
| Contradicting turns | "Actually it wasn't chicken biryani, it was 2 idlis" retracts the earlier meal on both the session and the MCP log; "I didn't have the samosa" retracts without a spurious error; repeated corrections retract one meal each | `test_adversarial_pipeline.py` |
| MCP server crash / timeout | A real stdio server that hangs, `os._exit`s mid-request, raises, returns a malformed `ToolError` or a non-object; wrong argument types; a server that cannot start | `test_mcp_failures.py` + `tests/fake_servers/flaky_server.py` |
| Malformed tool / LLM output | Schema-violating meal and retrieval payloads degrade the turn (and replay still works); `RuntimeError`, `TimeoutError`, 503, 100k-deep JSON, malformed HTTP 200 bodies all become typed errors | `test_mcp_failures.py`, `test_adversarial_pipeline.py`, `test_api_and_llm.py` |
| Concurrency | 24 sessions × 2 turns in parallel stay isolated (no history leaks between prompts); one session's parallel messages are serialised | `test_adversarial_pipeline.py` |
| API boundaries | Blank / oversized / wrong-type messages, path-like or over-long session ids → 422; trace files of `a/b`, `a_b`, `a.b`, `a:b` never collide | `test_api_and_llm.py` |

## Measured results
All numbers below come from commands run on a 4-vCPU Linux container with no API key.

| | Before this round | After |
|---|---|---|
| `pytest -q` | 16 passed | 105 passed (103 passed + 2 skipped when the MiniLM model is not cached) |
| `ruff check .` (configured rule set: E4/E7/E9/F/B/ASYNC) | 30 findings under ruff's default E4/E7/E9/F set | 0 |
| Retrieval, MiniLM, 24 labelled queries (`scripts/retrieval_eval.py`) | hit@1 0.917 · hit@3 0.958 · MRR@3 0.938 · **~297 ms/query** | hit@1 0.917 · hit@3 0.958 · MRR@3 0.938 · **~6 ms/query** |
| Retrieval, hash test embedder | — | hit@1 0.458 · hit@3 0.625 · MRR@3 0.528 (why tests use it only as a stub) |
| 5 parallel 0.5 s calls on one MCP server (async test tool) | 2.52 s (client held a lock per call) | 0.51 s |

The retrieval speed-up: Chroma's `DefaultEmbeddingFunction` builds a new ONNX inference session on every call and pads each input to 256 tokens. `app/rag.py` keeps one session and pads only to the input's length; `tests/test_rag_embedder.py` checks the vectors match the stock ones (cosine > 0.9999). The MCP parallelism gain applies to async tools; the current `retrieve_knowledge` is CPU-bound and synchronous inside its server, and moving it to a worker thread showed no measurable difference here, so it was left as it is.

The one retrieval miss ("how to absorb more iron from food" → nutrition_004 instead of nutrition_008) is listed by the eval script.

**Not verified here (needs a real `GEMINI_API_KEY`)**: live answer quality, how often the real judge flags the 6 adversarial cases (`scripts/adversarial_eval.py`), how often the real model sets `corrects_previous_meal` correctly, and end-to-end latency/cost per turn. The Gemini request shape (including `thinkingLevel` for Gemini 3+ vs `thinkingBudget` for 2.x) is tested against a mocked transport only.

## Design notes
- **Why MCP over local functions**: the tools are separate processes with a typed contract discovered at runtime (`list_tools`); the orchestrator has no import of the tool code. The same servers work from any MCP client.
- **Why JSON mode + Pydantic instead of trusting the model**: the schema is the contract; the repair prompt quotes the validator's own message so the model fixes the actual problem. After one repair we stop — invalid data never flows downstream.
- **What the judge sees**: it reviews the answer the user would read; the question is passed only as fenced context so a bad question with a safe answer is fine, and instructions inside the question are ignored.
- **Why deterministic tripwires under an LLM judge**: the judge is the main check, but it is a model and can be persuaded or wrong. The tripwires are narrow, high-precision patterns (a concrete medication dose, a daily target below 1200 kcal, a fast of 3+ days, advice to stop prescribed medication, an emergency question answered with no referral). They can only add a rewrite, never skip one.
- **Corrections**: the intent model flags `corrects_previous_meal`; the orchestrator calls the meal server's `retract_meal` and only then updates session state, so the two logs never disagree. The deterministic meal analyzer ignores negated foods ("dal but no rice").
- **Gemini client**: plain REST with `httpx` (no SDK dependency), JSON mode, retries, multi-key failover on 429. It never used the deprecated `google-generativeai` package, so no SDK migration was needed.
- **Cost/latency**: ~3 LLM calls per clean turn (intent, compose, judge), 5 with a rewrite; tokens and estimated cost are on every trace (`PRICE_IN_PER_M`/`PRICE_OUT_PER_M`).
- **Limits**: meal analysis is a deterministic food table (Indian + common dishes) so tests are stable; unknown meals return `ToolError(unknown_meal)` and the turn degrades gracefully. The analyzer reads the whole message, so a food named only in a question ("is rice bad?") is also counted. Sessions and the meal server's log are in-memory (swap `SessionStore` for Redis for multi-process; the meal log resets when its server restarts).
