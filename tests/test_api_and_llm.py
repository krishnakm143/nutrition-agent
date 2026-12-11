"""HTTP contract (request validation, trace isolation, replay) and the
Gemini REST client against a mocked transport — no network, no key."""
import json

import httpx
import pytest

from app.llm import GeminiLLM, LLMError
from app.main import app
from app.schemas import ReplayTrace
from app.tracing import TraceStore


@pytest.fixture
async def client(make_orch):
    orch, _ = make_orch()
    app.state.orchestrator = orch                        # lifespan not run: no real LLM is constructed
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.mark.parametrize("body", [
    {"session_id": "u1", "message": ""},
    {"session_id": "u1", "message": "   \n\t "},                    # blank after strip
    {"session_id": "u1", "message": "x" * 4001},                    # oversized
    {"session_id": "u1", "message": 123},                           # wrong type
    {"session_id": "", "message": "hi"},
    {"session_id": "../../etc/passwd", "message": "hi"},            # path-ish id
    {"session_id": "a" * 129, "message": "hi"},
    {"message": "hi"},                                              # missing field
])
async def test_chat_rejects_bad_requests_with_422(client, body):
    r = await client.post("/chat", json=body)
    assert r.status_code == 422


async def test_chat_replay_and_traces_round_trip(client):
    r = await client.post("/chat", json={"session_id": "api-1", "message": "  I had an apple  "})
    assert r.status_code == 200 and r.json()["meal_analysis"]["estimated_calories"] == 95
    rp = await client.post("/replay/api-1/1")
    assert rp.status_code == 200 and rp.json()["replayed"] is True and rp.json()["trace_id"] == r.json()["trace_id"]
    assert (await client.post("/replay/api-1/7")).status_code == 404
    assert (await client.get("/sessions/nobody")).status_code == 404
    traces = (await client.get("/traces/api-1")).json()
    assert len(traces) == 1 and traces[0]["user_message"] == "I had an apple"


def test_trace_files_never_collide_between_sessions(tmp_path):
    store = TraceStore(tmp_path)
    ids = ["a/b", "a_b", "a.b", "a:b"]
    assert len({store.path(i) for i in ids}) == len(ids)
    assert all(store.path(i).parent == tmp_path for i in ids + ["../../x", "..", "/abs"])
    for i, sid in enumerate(ids):
        store.save(ReplayTrace(trace_id=f"t{i}", session_id=sid, turn_id=1, user_message=sid))
    assert [store.load(sid, 1).trace_id for sid in ids] == ["t0", "t1", "t2", "t3"]
    assert [len(store.list(sid)) for sid in ids] == [1, 1, 1, 1]


# ---------------------------------------------------------------- Gemini client
def _ok(text="{}", **usage):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]}}],
                                     "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, **usage}})


async def test_gemini_payload_uses_thinking_level_for_gemini3_and_budget_for_gemini2():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.url.path, req.headers["x-goog-api-key"], json.loads(req.content)))
        return _ok('{"ok": true}')

    g3 = GeminiLLM(api_key="k", model="gemini-3.1-flash-lite", thinking_level="", transport=httpx.MockTransport(handler))
    res = await g3.complete_json("p", "sys", "user")
    assert res.text == '{"ok": true}' and res.tokens_in == 10                # thought parts are dropped
    assert "thinkingConfig" not in seen[-1][2]["generationConfig"]           # model default, no legacy budget
    g3m = GeminiLLM(api_key="k", model="gemini-3.1-flash-lite", thinking_level="minimal", transport=httpx.MockTransport(handler))
    await g3m.complete_json("p", "sys", "user")
    assert seen[-1][2]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    g2 = GeminiLLM(api_key="k", model="gemini-2.5-flash", transport=httpx.MockTransport(handler))
    await g2.complete_json("p", "sys", "user")
    assert seen[-1][2]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert seen[-1][0] == "/v1beta/models/gemini-2.5-flash:generateContent"
    for c in (g3, g3m, g2):
        await c.aclose()


async def test_gemini_rotates_key_on_429_and_gives_up_on_400():
    keys = []

    def handler(req):
        keys.append(req.headers["x-goog-api-key"])
        return httpx.Response(429, text="quota") if req.headers["x-goog-api-key"] == "k1" else _ok()

    g = GeminiLLM(api_key="k1,k2", transport=httpx.MockTransport(handler))
    await g.complete_json("p", "s", "u")
    assert keys == ["k1", "k2"]
    await g.aclose()
    calls = []
    g = GeminiLLM(api_key="k", transport=httpx.MockTransport(lambda req: calls.append(1) or httpx.Response(400, text="bad")))
    with pytest.raises(LLMError) as e:
        await g.complete_json("p", "s", "u")
    assert e.value.status == 400 and not e.value.retryable and len(calls) == 1
    await g.aclose()


@pytest.mark.parametrize("bad", [
    httpx.Response(200, text="<html>proxy error</html>"),
    httpx.Response(200, json={"candidates": "nope"}),
    httpx.Response(200, json=["unexpected", "list"]),
])
async def test_gemini_malformed_200_is_a_retryable_llm_error(bad, monkeypatch):
    monkeypatch.setattr("app.llm.asyncio.sleep", _no_sleep)
    g = GeminiLLM(api_key="k", max_attempts=2, transport=httpx.MockTransport(lambda req: bad))
    with pytest.raises(LLMError) as e:
        await g.complete_json("p", "s", "u")
    assert e.value.retryable and "malformed" in str(e.value)
    await g.aclose()


async def test_gemini_transport_error_retries_then_raises(monkeypatch):
    monkeypatch.setattr("app.llm.asyncio.sleep", _no_sleep)
    n = []

    def handler(req):
        n.append(1)
        raise httpx.ConnectTimeout("slow", request=req)

    g = GeminiLLM(api_key="k", max_attempts=3, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as e:
        await g.complete_json("p", "s", "u")
    assert len(n) == 3 and e.value.retryable
    await g.aclose()


def test_gemini_requires_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    with pytest.raises(LLMError):
        GeminiLLM(api_key="")


async def _no_sleep(*_):
    return None
