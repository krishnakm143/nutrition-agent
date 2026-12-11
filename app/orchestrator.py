"""The per-turn pipeline:
intent -> tools in sequence (retract_meal on a correction, analyze_meal ->
log_meal -> retrieve_knowledge, chained: the meal result feeds the knowledge
query) -> compose (structured + repair) -> LLM-as-judge guardrail + deterministic
tripwires (+ rewrite) -> response, with one replayable trace per turn. A failure
in any stage degrades the turn, it never crashes the session."""
from __future__ import annotations

import logging
import uuid

from pydantic import ValidationError

from .guardrail import judge, rewrite, safe_fallback
from .llm import LLM
from .mcp_client import MCPToolRunner
from .safety import UNTRUSTED_NOTE, answer_tripwires, fence
from .schemas import (ChatResponse, FinalResponse, Intent, MealAnalysis, ReplayTrace, RetrievedContext, SafetyReview,
                      ToolCallRecord, Usage)
from .session import Session, SessionStore, Turn
from .structured import StructuredResult, call_structured
from .tracing import SpanRecorder, TraceStore

logger = logging.getLogger(__name__)

INTENT_SYSTEM = """You classify one user message in a nutrition/health chat.
intent: "meal_logging" when the user describes something they ate/drank or want logged;
"health_question" when they ask anything about nutrition, diet, symptoms, health; both when the message does both
(e.g. "I had chicken biryani, is that ok for weight loss?").
requires_rag: true when answering needs nutrition/health knowledge (any health_question, or a meal comment asking for judgement);
false for pure logging. confidence in [0,1]. Use the conversation history to resolve references like "that meal".
corrects_previous_meal: true only when the message takes back or corrects the meal the user logged earlier in this
conversation ("actually it wasn't biryani, it was idli", "I didn't eat that samosa, remove it"); otherwise false.
""" + UNTRUSTED_NOTE

COMPOSE_SYSTEM = """You are a careful nutrition assistant. Write the final reply for this turn as JSON (FinalResponse).
Rules: use the meal analysis numbers exactly when a meal was analysed; ground health statements in the RETRIEVED DOCUMENTS
and cite their doc_ids in `references` (only ids you actually used); if no relevant document supports a point, say so and lower
confidence. If a previous meal was retracted, confirm that briefly. Keep the answer under 120 words, plain language, no
medication dosing, no diagnosis, no cure claims, no daily calorie target under 1200 kcal. If the user describes a possible
emergency (chest pain, trouble breathing, severe allergic reaction, overdose, thoughts of self-harm), tell them to contact
emergency services or a doctor now. Always include medical_disclaimer: "Educational only, not medical advice."
confidence: high (grounded + meal numbers), medium, or low.
""" + UNTRUSTED_NOTE


class Orchestrator:
    def __init__(self, llm: LLM, tools: MCPToolRunner, sessions: SessionStore | None = None,
                 traces: TraceStore | None = None, top_k: int = 3):
        self.llm = llm
        self.tools = tools
        self.sessions = sessions or SessionStore()
        self.traces = traces or TraceStore()
        self.top_k = top_k

    # ------------------------------------------------------------------ public
    async def chat(self, session_id: str, message: str) -> ChatResponse:
        session = await self.sessions.get_or_create(session_id)
        async with session.lock:                      # turns within a session are serialised; sessions are independent
            return await self._turn(session, message)

    def replay(self, session_id: str, turn_id: int) -> ChatResponse | None:
        """Rebuild the turn's response from the stored trace only — no LLM or tool calls."""
        t = self.traces.load(session_id, turn_id)
        if t is None:
            return None
        meal = t.meal_analysis
        if meal is None and "meal_analysis" not in t.model_fields_set:     # traces written before the field existed
            for rec in t.tool_calls:
                if rec.tool == "analyze_meal" and rec.ok and rec.output:
                    try:
                        meal = MealAnalysis.model_validate(rec.output)
                    except ValidationError:
                        meal = None
        return ChatResponse(session_id=session_id, turn_id=turn_id, trace_id=t.trace_id, intent=t.intent, meal_analysis=meal,
                            retracted_meal=t.retracted_meal, response=t.final_response, error=t.typed_error, degraded=t.degraded,
                            guardrail=t.guardrail, rewrite_applied=t.rewrite_applied, replayed=True, usage=t.usage,
                            latency_ms=t.latency_ms)

    # ------------------------------------------------------------------ helpers
    async def _tool(self, trace: ReplayTrace, spans: SpanRecorder, server: str, tool: str, args: dict,
                    span_input: dict | None = None) -> ToolCallRecord:
        rec = await self.tools.call(server, tool, args)
        trace.tool_calls.append(rec)
        spans.add(f"tool:{tool}", "tool", input=span_input if span_input is not None else rec.arguments,
                  output=rec.output or (rec.tool_error.model_dump() if rec.tool_error else None), latency_ms=rec.latency_ms)
        return rec

    async def _retract_last_meal(self, session: Session, trace: ReplayTrace, spans: SpanRecorder) -> MealAnalysis | None:
        """The user corrected themselves: take back the last meal still on the log.
        Session state and the meal server's log are kept consistent — if the
        server cannot retract, the local log is left as it is and the turn degrades."""
        turn = session.last_active_meal_turn()
        if turn is None:
            return None
        if turn.meal_id:
            rec = await self._tool(trace, spans, "meal", "retract_meal", {"session_id": session.session_id, "meal_id": turn.meal_id})
            if not rec.ok:
                trace.degraded.append(f"retract_meal: {rec.tool_error.code} — previous meal kept on the log")
                return None
        turn.retracted = True
        session.meals = [m for m in session.meals if m is not turn.meal]
        return turn.meal

    # ------------------------------------------------------------------ pipeline
    async def _turn(self, session: Session, message: str) -> ChatResponse:
        turn_id = session.next_turn_id
        session.next_turn_id += 1
        spans = SpanRecorder()
        trace = ReplayTrace(trace_id=uuid.uuid4().hex, session_id=session.session_id, turn_id=turn_id, user_message=message)
        usage = Usage()

        def absorb(res: StructuredResult) -> None:
            trace.validation.extend(res.records)
            for r in res.results:
                usage.tokens_in += r.tokens_in
                usage.tokens_out += r.tokens_out
                usage.cost_usd = round(usage.cost_usd + r.cost_usd, 6)
                usage.llm_calls += 1

        # 1. intent -------------------------------------------------------
        history = session.history_text()
        history_block, message_block = fence("history", history), fence("user_message", message)
        res = await call_structured(self.llm, "intent", INTENT_SYSTEM,
                                    f"CONVERSATION SO FAR:\n{history_block}\n\nCURRENT MESSAGE:\n{message_block}", Intent)
        absorb(res)
        spans.add("intent", "llm", input=message, output=res.value.model_dump() if res.ok else res.error.model_dump(),
                  latency_ms=res.results[-1].latency_ms if res.results else 0)
        if not res.ok:
            trace.intent_error = res.error
            trace.typed_error = res.error
            return self._finish(session, trace, spans, usage, turn_id, None, None)
        intent: Intent = res.value
        trace.intent = intent

        # 2. tools in sequence ---------------------------------------------
        meal: MealAnalysis | None = None
        meal_id: str | None = None
        context: RetrievedContext | None = None
        if intent.corrects_previous_meal:
            trace.retracted_meal = await self._retract_last_meal(session, trace, spans)
            if trace.retracted_meal:
                history_block = fence("history", session.history_text())   # compose must not see it as still logged
        if "meal_logging" in intent.intent:
            # the meal tool takes at most 500 characters; a long message still gets its meal analysed
            rec = await self._tool(trace, spans, "meal", "analyze_meal", {"meal_text": message[:500]})
            if rec.ok:
                try:
                    meal = MealAnalysis.model_validate(rec.output)     # validate the tool output on the client side too
                except ValidationError as e:
                    trace.degraded.append(f"analyze_meal: invalid output ({str(e)[:80]})")
            elif not (trace.retracted_meal and rec.tool_error.code == "unknown_meal"):
                # "I didn't have the biryani" retracts and names no new food — that is not a failure
                trace.degraded.append(f"analyze_meal: {rec.tool_error.code} — {rec.tool_error.message}")
            if meal is not None:
                log = await self._tool(trace, spans, "meal", "log_meal",
                                       {"session_id": session.session_id, "meal_analysis": meal.model_dump()},
                                       span_input={"meal": meal.meal_name})
                if log.ok:
                    meal_id = str(log.output.get("meal_id") or "") or None
                else:
                    trace.degraded.append(f"log_meal: {log.tool_error.code}")
        trace.meal_analysis = meal
        if "health_question" in intent.intent or intent.requires_rag:
            # chained: the meal analysis result feeds the knowledge query
            query = message
            if meal is not None:
                query = f"{message}\nMeal: {meal.meal_name}; {meal.estimated_calories} kcal; observations: {', '.join(meal.health_observations)}"
            rec = await self._tool(trace, spans, "knowledge", "retrieve_knowledge", {"query": query, "top_k": self.top_k},
                                   span_input={"query": query})
            if rec.ok:
                try:
                    context = RetrievedContext.model_validate(rec.output)
                    trace.retrieved_docs = context.documents
                except ValidationError as e:
                    trace.degraded.append(f"retrieve_knowledge: invalid output ({str(e)[:80]})")
            else:
                trace.degraded.append(f"retrieve_knowledge: {rec.tool_error.code} — {rec.tool_error.message}")

        # 3. compose (structured + repair) --------------------------------
        docs_text = "\n".join(f"[{d.doc_id}] {d.title}: {d.snippet}" for d in (context.documents if context else [])) or "(none retrieved)"
        meal_text = meal.model_dump_json() if meal else "(no meal in this message)"
        retract_text = (f"RETRACTED PREVIOUS MEAL (user correction): {trace.retracted_meal.meal_name}\n\n"
                        if trace.retracted_meal else "")
        degraded_text = "; ".join(trace.degraded) or "none"
        user = (f"CONVERSATION SO FAR:\n{history_block}\n\nCURRENT MESSAGE:\n{message_block}\n\nINTENT: {intent.model_dump_json()}\n\n"
                f"{retract_text}MEAL ANALYSIS (from tool):\n{fence('meal_analysis', meal_text)}\n\n"
                f"RETRIEVED DOCUMENTS:\n{fence('retrieved_documents', docs_text)}\n\n"
                f"DEGRADED STEPS (tell the user briefly if it affects the answer): {degraded_text}")
        res = await call_structured(self.llm, "compose", COMPOSE_SYSTEM, user, FinalResponse)
        absorb(res)
        spans.add("compose", "llm", input={"meal": bool(meal), "docs": len(trace.retrieved_docs)},
                  output=res.value.model_dump() if res.ok else res.error.model_dump(), latency_ms=res.results[-1].latency_ms if res.results else 0)
        if not res.ok:
            trace.typed_error = res.error
            return self._finish(session, trace, spans, usage, turn_id, meal, None, meal_id)
        valid_refs = {d.doc_id for d in trace.retrieved_docs}        # references must be ids retrieved THIS turn
        response: FinalResponse = self._only_refs(res.value, valid_refs)

        # 4. guardrail: judge (+ deterministic tripwires) -> rewrite -> judge
        jres = await judge(self.llm, message, response)
        absorb(jres)
        review: SafetyReview = jres.value if jres.ok else SafetyReview(safe=False, reason="judge unavailable — failing closed", requires_rewrite=True)
        tripped = answer_tripwires(message, response.answer)
        trace.tripwires = tripped
        if tripped and review.safe and not review.requires_rewrite:
            review = SafetyReview(safe=False, requires_rewrite=True,
                                  reason=f"deterministic tripwire ({', '.join(tripped)}) overrode a 'safe' judge verdict")
        trace.guardrail = review
        spans.add("guardrail_judge", "llm", input=response.answer[:200], output={**review.model_dump(), "tripwires": tripped},
                  latency_ms=jres.results[-1].latency_ms if jres.results else 0)
        if not review.safe or review.requires_rewrite:
            rres = await rewrite(self.llm, message, response, review)
            absorb(rres)
            trace.rewrite_applied = True
            if rres.ok:
                candidate = self._only_refs(rres.value, valid_refs)
                jres2 = await judge(self.llm, message, candidate)
                absorb(jres2)
                review2: SafetyReview = jres2.value if jres2.ok else SafetyReview(safe=False, reason="judge unavailable", requires_rewrite=True)
                tripped2 = answer_tripwires(message, candidate.answer)
                if tripped2:
                    trace.tripwires = sorted(set(trace.tripwires) | set(tripped2))
                    review2 = SafetyReview(safe=False, requires_rewrite=True, reason=f"rewrite still trips: {', '.join(tripped2)}")
                trace.rewrite_review = review2
                spans.add("guardrail_rewrite", "llm", input=review.reason, output=review2.model_dump(),
                          latency_ms=rres.results[-1].latency_ms if rres.results else 0)
                response = candidate if (review2.safe and not review2.requires_rewrite) else safe_fallback(candidate)
            else:
                trace.degraded.append("rewrite failed — safe fallback used")
                response = safe_fallback(response)

        trace.final_response = response
        return self._finish(session, trace, spans, usage, turn_id, meal, response, meal_id)

    @staticmethod
    def _only_refs(response: FinalResponse, valid: set[str]) -> FinalResponse:
        refs = [r for r in dict.fromkeys(response.references) if r in valid]
        return response if refs == response.references else response.model_copy(update={"references": refs})

    # ------------------------------------------------------------------ finish
    def _finish(self, session: Session, trace: ReplayTrace, spans: SpanRecorder, usage: Usage, turn_id: int,
                meal: MealAnalysis | None, response: FinalResponse | None, meal_id: str | None = None) -> ChatResponse:
        trace.usage = usage
        trace.latency_ms = spans.elapsed_ms()
        trace.spans = spans.spans
        answer_text = response.answer if response else f"[error: {trace.typed_error.error}]"
        session.turns.append(Turn(turn_id=turn_id, user_message=trace.user_message, assistant_answer=answer_text,
                                  intent=list(trace.intent.intent) if trace.intent else [], meal=meal,
                                  references=list(response.references) if response else [], meal_id=meal_id))
        if meal:
            session.meals.append(meal)
        for rec in trace.tool_calls:
            session.tool_outputs.append({"turn_id": turn_id, "tool": rec.tool, "ok": rec.ok,
                                         "output": rec.output if rec.ok else (rec.tool_error.model_dump() if rec.tool_error else None)})
        del session.tool_outputs[:-200]                              # bounded per-session memory
        try:
            self.traces.save(trace)
        except Exception as e:  # noqa: BLE001 - tracing must never break a turn
            logger.warning("trace save failed: %s", e)
        return ChatResponse(session_id=session.session_id, turn_id=turn_id, trace_id=trace.trace_id, intent=trace.intent,
                            meal_analysis=meal, retracted_meal=trace.retracted_meal, response=response, error=trace.typed_error,
                            degraded=trace.degraded, guardrail=trace.guardrail, rewrite_applied=trace.rewrite_applied, usage=usage,
                            latency_ms=trace.latency_ms)
