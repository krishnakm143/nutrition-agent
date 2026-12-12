"""MCP transport failure modes against a real (deliberately broken) stdio
server: hangs, crashes, exceptions, malformed payloads, a server that cannot
start, and the orchestrator degrading — not crashing — on bad tool output."""
import asyncio

import pytest

from app.llm import ScriptedLLM
from app.mcp_client import MCPToolRunner
from app.orchestrator import Orchestrator
from app.session import SessionStore

from .conftest import ROOT

FLAKY = ["-m", "tests.fake_servers.flaky_server"]


@pytest.fixture
async def flaky():
    async with MCPToolRunner(cwd=str(ROOT), timeout_s=1.5, servers={"flaky": FLAKY}) as runner:
        yield runner


async def _pid(runner) -> int:
    rec = await runner.call("flaky", "pid", {})
    assert rec.ok, rec.tool_error
    return rec.output["pid"]


async def test_timeout_becomes_tool_error_and_server_recovers(flaky):
    rec = await flaky.call("flaky", "slow", {"seconds": 10})
    assert rec.ok is False and rec.tool_error.code == "timeout" and rec.attempts == 2
    assert rec.latency_ms < 8000                                   # 2 x 1.5 s budget + restart, not 2 x 10 s
    ok = await flaky.call("flaky", "slow", {"seconds": 0.01})     # a fresh server process answers
    assert ok.ok and ok.output == {"slept": 0.01}


async def test_server_crash_is_a_retryable_transport_error_then_restart(flaky):
    before = await _pid(flaky)
    rec = await flaky.call("flaky", "crash", {})
    assert rec.ok is False and rec.tool_error.code in {"transport", "timeout"} and rec.tool_error.retryable
    after = await _pid(flaky)
    assert after != before                                          # the runner restarted the dead process


async def test_tool_exception_is_server_error_without_restart(flaky):
    before = await _pid(flaky)
    rec = await flaky.call("flaky", "raises", {})
    assert rec.ok is False and rec.tool_error.code == "server_error" and "boom" in rec.tool_error.message
    assert rec.attempts == 1 and await _pid(flaky) == before


async def test_malformed_tool_error_payload_does_not_restart_server(flaky):
    before = await _pid(flaky)
    rec = await flaky.call("flaky", "bad_tool_error", {})
    assert rec.ok is False and rec.tool_error.code == "bad_output" and rec.attempts == 1
    assert await _pid(flaky) == before


async def test_non_object_output_is_bad_output(flaky):
    rec = await flaky.call("flaky", "not_object", {})
    assert rec.ok is False and rec.tool_error.code == "bad_output"


async def test_wrong_argument_types_are_a_tool_error(flaky):
    rec = await flaky.call("flaky", "slow", {"seconds": "a long time"})
    assert rec.ok is False and rec.tool_error.code == "server_error"


async def test_unknown_server_and_unstartable_server(tmp_path):
    async with MCPToolRunner(cwd=str(ROOT), timeout_s=2, init_timeout_s=20,
                             servers={"ghost": ["-m", "tests.fake_servers.does_not_exist"]}) as runner:
        rec = await runner.call("nope", "x", {})
        assert rec.ok is False and rec.tool_error.code == "unknown_server"
        rec = await runner.call("ghost", "x", {})
        assert rec.ok is False and rec.tool_error.code in {"transport", "timeout"} and rec.attempts == 2


async def test_concurrent_calls_on_one_server_are_not_serialised(flaky):
    """Five 0.5 s calls in parallel finish in well under 5 x 0.5 s: the client
    no longer holds a per-server lock for the duration of a call."""
    await _pid(flaky)                                               # warm the process
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    recs = await asyncio.gather(*(flaky.call("flaky", "slow", {"seconds": 0.5}) for _ in range(5)))
    assert all(r.ok for r in recs)
    assert loop.time() - t0 < 1.5


async def test_orchestrator_degrades_on_malformed_tool_outputs(traces, script):
    """Both tools answer with schema-violating payloads: the turn still
    produces a guarded answer, records why, and replay works."""
    async with MCPToolRunner(cwd=str(ROOT), timeout_s=5, servers={"meal": FLAKY, "knowledge": FLAKY}) as runner:
        orch = Orchestrator(ScriptedLLM(script), runner, SessionStore(), traces)
        r = await orch.chat("bad-tools", "I had chicken biryani, is that ok for weight loss?")
        assert r.error is None and r.response is not None and r.meal_analysis is None
        assert any(d.startswith("analyze_meal: invalid output") for d in r.degraded)
        assert any(d.startswith("retrieve_knowledge: invalid output") for d in r.degraded)
        assert r.response.references == []                         # nothing was retrieved, so nothing may be cited
        assert orch.replay("bad-tools", 1).meal_analysis is None    # replay does not trip over the bad output
        assert orch.sessions.get("bad-tools").meals == []
