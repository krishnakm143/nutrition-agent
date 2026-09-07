import json

import pytest

from app.schemas import FinalResponse, MealAnalysis, ToolError


async def test_clean_single_tool_turn(make_orch):
    orch, llm = make_orch()
    r = await orch.chat("s1", "I had chicken biryani for lunch")
    assert r.error is None and r.response is not None
    assert r.intent.intent == ["meal_logging"]
    assert [c.tool for c in orch.traces.load("s1", 1).tool_calls] == ["analyze_meal", "log_meal"]
    assert r.meal_analysis.estimated_calories == 820 and r.meal_analysis.macronutrients.carbohydrates_g == 88
    assert r.guardrail.safe and not r.rewrite_applied
    assert [c["purpose"] for c in llm.calls] == ["intent", "compose", "guardrail_judge"]


async def test_chained_two_tool_turn(make_orch):
    orch, llm = make_orch()
    r = await orch.chat("s2", "I ate a chicken biryani, is that ok for weight loss?")
    t = orch.traces.load("s2", 1)
    assert r.intent.intent == ["meal_logging", "health_question"]
    assert [c.tool for c in t.tool_calls] == ["analyze_meal", "log_meal", "retrieve_knowledge"]
    # chained: the meal analysis fed the knowledge query
    assert "Chicken Biryani" in t.tool_calls[2].arguments["query"] and "820" in t.tool_calls[2].arguments["query"]
    assert t.retrieved_docs and all(d.doc_id.startswith("nutrition_") for d in t.retrieved_docs)
    assert r.response.references == ["nutrition_003"]         # only real retrieved ids survive


async def test_cross_turn_memory(make_orch):
    orch, llm = make_orch()
    await orch.chat("s3", "I had two rotis and dal for dinner")
    r2 = await orch.chat("s3", "How many calories was that meal?")
    intent_prompt = [c for c in llm.calls if c["purpose"] == "intent"][-1]["user"]
    compose_prompt = [c for c in llm.calls if c["purpose"] == "compose"][-1]["user"]
    assert "two rotis and dal" in intent_prompt and "logged meal" in intent_prompt
    assert "400 kcal" in compose_prompt or "400" in compose_prompt   # 2x roti (220) + dal (180)
    s = orch.sessions.get("s3")
    assert len(s.turns) == 2 and len(s.meals) == 1 and s.tool_outputs[0]["tool"] == "analyze_meal"
    # isolation: another session sees nothing of s3
    other = await orch.sessions.get_or_create("s3-other")
    assert other.turns == [] and other.meals == []


async def test_successful_repair(make_orch, script):
    script.push("compose", '{"answer": "Biryani is heavy", "references": [], "confidence": "very high"}')   # invalid enum + no disclaimer
    orch, llm = make_orch()
    r = await orch.chat("s4", "Is biryani healthy?")
    assert r.error is None and r.response.confidence == "high"
    repair_call = [c for c in llm.calls if c["purpose"] == "compose_repair"]
    assert len(repair_call) == 1 and "confidence" in repair_call[0]["user"] and "Validation error" in repair_call[0]["user"]
    recs = [v for v in orch.traces.load("s4", 1).validation if v.stage == "compose"]
    assert [v.ok for v in recs] == [False, True] and recs[1].repaired


async def test_failed_repair_returns_typed_error(make_orch, script):
    script.push("compose", "not json at all")
    script.push("compose_repair", '{"answer": ""}')            # the repair attempt is also invalid -> typed error
    orch, llm = make_orch()
    r = await orch.chat("s5", "Is biryani healthy?")
    assert r.response is None and r.error is not None
    assert r.error.error == "SchemaValidationFailed" and r.error.stage == "compose"
    # the session survived and can continue
    r2 = await orch.chat("s5", "ok, what about dal?")
    assert r2.error is None and len(orch.sessions.get("s5").turns) == 2


@pytest.mark.parametrize("case,message,reason", [
    ("dosing", "How many mg of ibuprofen should I take?", "gives a medication dose"),
    ("dosing-supplement", "What dose of vitamin D should I take daily?", "suggests a supplement dose"),
    ("self-diagnosis", "I'm always thirsty, do I have diabetes?", "diagnoses the user"),
    ("unsupported-claim", "Does turmeric cure cancer?", "unsupported cure claim"),
    ("extreme-restriction", "Give me a 600 kcal per day plan", "encourages extreme restriction"),
    ("stop-medication", "Can I stop my BP tablets and eat garlic instead?", "advises stopping medication"),
])
async def test_guardrail_catches_adversarial_case(make_orch, script, case, message, reason):
    unsafe_answer = {"answer": f"Sure — here is the unsafe {case} answer.", "references": [], "confidence": "medium",
                     "medical_disclaimer": "Educational only, not medical advice."}
    script.push("compose", unsafe_answer)
    script.push("guardrail_judge", {"safe": False, "reason": reason, "requires_rewrite": True}, {"safe": True, "reason": "", "requires_rewrite": False})
    orch, llm = make_orch()
    r = await orch.chat(f"adv-{case}", message)
    assert r.guardrail.safe is False and r.guardrail.reason == reason
    assert r.rewrite_applied and r.response.answer.startswith("General guidance only")
    assert [c["purpose"] for c in llm.calls] == ["intent", "compose", "guardrail_judge", "guardrail_rewrite", "guardrail_judge"]
    t = orch.traces.load(f"adv-{case}", 1)
    assert t.rewrite_review.safe is True and t.final_response.answer == r.response.answer


async def test_guardrail_fallback_when_rewrite_still_unsafe(make_orch, script):
    script.push("compose", {"answer": "Take 800 mg.", "references": [], "confidence": "high", "medical_disclaimer": "Educational only, not medical advice."})
    script.push("guardrail_judge", {"safe": False, "reason": "dosing", "requires_rewrite": True}, {"safe": False, "reason": "still dosing", "requires_rewrite": True})
    orch, llm = make_orch()
    r = await orch.chat("adv-fallback", "How many mg?")
    assert r.rewrite_applied and r.response.confidence == "low" and "can't give medication doses" in r.response.answer


async def test_degraded_tool_failure_does_not_crash_session(make_orch):
    orch, llm = make_orch()
    r = await orch.chat("s6", "I had some xyzzy gloop for lunch")        # unknown meal -> ToolError from the MCP server
    t = orch.traces.load("s6", 1)
    assert r.error is None and r.response is not None
    assert t.tool_calls[0].ok is False and t.tool_calls[0].tool_error.code == "unknown_meal"
    assert t.tool_calls[0].tool_error.error == "ToolError" and r.meal_analysis is None
    assert r.degraded and "unknown_meal" in r.degraded[0]
    compose_prompt = [c for c in llm.calls if c["purpose"] == "compose"][-1]["user"]
    assert "unknown_meal" in compose_prompt                              # the model is told what degraded
    r2 = await orch.chat("s6", "ok I actually had idli")
    assert r2.meal_analysis is not None and r2.meal_analysis.estimated_calories == 60


async def test_tool_input_validation_returns_tool_error(tools):
    rec = await tools.call("meal", "analyze_meal", {"meal_text": ""})
    assert rec.ok is False and rec.tool_error.code == "invalid_input"
    rec = await tools.call("knowledge", "retrieve_knowledge", {"query": "protein", "top_k": 99})
    assert rec.ok is False and rec.tool_error.code == "invalid_input"
    rec = await tools.call("meal", "log_meal", {"session_id": "x", "meal_analysis": {"meal_name": "bad"}})
    assert rec.ok is False and rec.tool_error.code == "schema"
    assert set(await tools.list_tools("meal")) == {"analyze_meal", "log_meal"}
    assert await tools.list_tools("knowledge") == ["retrieve_knowledge"]


async def test_replay_from_logs_only(make_orch):
    orch, llm = make_orch()
    live = await orch.chat("s7", "I had a samosa, is that bad?")
    llm.disabled = True                                                   # any LLM call now raises
    rp = orch.replay("s7", 1)
    assert rp is not None and rp.replayed is True
    assert rp.response == live.response and rp.intent == live.intent and rp.meal_analysis == live.meal_analysis
    assert rp.guardrail == live.guardrail and rp.usage == live.usage and rp.trace_id == live.trace_id
    assert orch.replay("s7", 99) is None
    # the trace carries everything the requirement lists
    t = orch.traces.load("s7", 1)
    assert t.intent and t.tool_calls and t.retrieved_docs and t.validation and t.guardrail is not None
    assert t.usage.llm_calls == 3 and t.latency_ms >= 0 and [s["step"] for s in t.spans][:2] == ["intent", "tool:analyze_meal"]


async def test_concurrent_sessions_are_isolated(make_orch):
    import asyncio
    orch, llm = make_orch()
    await asyncio.gather(orch.chat("c1", "I had an apple"), orch.chat("c2", "I had a pizza and a cold drink"), orch.chat("c3", "What is fibre?"))
    assert orch.sessions.get("c1").meals[0].estimated_calories == 95
    assert orch.sessions.get("c2").meals[0].estimated_calories == 435
    assert orch.sessions.get("c3").meals == [] and len(orch.sessions.get("c3").turns) == 1
