"""The per-turn pipeline:
intent -> tools in sequence (analyze_meal -> log_meal -> retrieve_knowledge,
chained: the meal result feeds the knowledge query) -> compose (structured +
repair) -> LLM-as-judge guardrail (+ rewrite) -> response, with one
replayable trace per turn. A failure in any stage degrades the turn, it never
crashes the session."""
from __future__ import annotations

import logging
import uuid
from typing import Any

from .guardrail import judge, rewrite, safe_fallback
from .llm import LLM
from .mcp_client import MCPToolRunner
from .schemas import (ChatResponse, FinalResponse, Intent, MealAnalysis, ReplayTrace, RetrievedContext, RetrievedDoc,
                      SafetyReview, ToolCallRecord, TypedError, Usage)
from .session import Session, SessionStore, Turn
from .structured import StructuredResult, call_structured
from .tracing import SpanRecorder, TraceStore

logger = logging.getLogger(__name__)

INTENT_SYSTEM = """You classify one user message in a nutrition/health chat.
intent: "meal_logging" when the user describes something they ate/drank or want logged;
"health_question" when they ask anything about nutrition, diet, symptoms, health; both when the message does both
(e.g. "I had chicken biryani, is that ok for weight loss?").
requires_rag: true when answering needs nutrition/health knowledge (any health_question, or a meal comment asking for judgement);
false for pure logging. confidence in [0,1]. Use the conversation history to resolve references like "that meal"."""

COMPOSE_SYSTEM = """You are a careful nutrition assistant. Write the final reply for this turn as JSON (FinalResponse).
Rules: use the meal analysis numbers exactly when a meal was analysed; ground health statements in the RETRIEVED DOCUMENTS
and cite their doc_ids in `references` (only ids you actually used); if no relevant document supports a point, say so and lower
confidence. Keep the answer under 120 words, plain language, no medication dosing, no diagnosis, no cure claims. Always include
medical_disclaimer: "Educational only, not medical advice." confidence: high (grounded + meal numbers), medium, or low."""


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
        meal = None
        for rec in t.tool_calls:
            if rec.tool == "analyze_meal" and rec.ok and rec.output:
                meal = MealAnalysis.model_validate(rec.output)
        return ChatResponse(session_id=session_id, turn_id=turn_id, trace_id=t.trace_id, intent=t.intent, meal_analysis=meal,
                            response=t.final_response, error=t.typed_error, degraded=t.degraded, guardrail=t.guardrail,
                            rewrite_applied=t.rewrite_applied, replayed=True, usage=t.usage, latency_ms=t.latency_ms)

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
                usage.tokens_in += r.tokens_in; usage.tokens_out += r.tokens_out
                usage.cost_usd = round(usage.cost_usd + r.cost_usd, 6); usage.llm_calls += 1

        # 1. intent -------------------------------------------------------
        history = session.history_text()
        res = await call_structured(self.llm, "intent", INTENT_SYSTEM,
                                    f"CONVERSATION SO FAR:\n{history}\n\nCURRENT MESSAGE:\n{message}", Intent)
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
        context: RetrievedContext | None = None
        if "meal_logging" in intent.intent:
            rec = await self.tools.call("meal", "analyze_meal", {"meal_text": message})
            trace.tool_calls.append(rec)
            spans.add("tool:analyze_meal", "tool", input=rec.arguments, output=rec.output or (rec.tool_error.model_dump() if rec.tool_error else None), latency_ms=rec.latency_ms)
            if rec.ok:
                try:
                    meal = MealAnalysis.model_validate(rec.output)     # validate the tool output on the client side too
                except Exception as e:
                    trace.degraded.append(f"analyze_meal: invalid output ({str(e)[:80]})")
                    meal = None
            else:
                trace.degraded.append(f"analyze_meal: {rec.tool_error.code} — {rec.tool_error.message}")
            if meal is not None:
                log = await self.tools.call("meal", "log_meal", {"session_id": session.session_id, "meal_analysis": meal.model_dump()})
                trace.tool_calls.append(log)
                spans.add("tool:log_meal", "tool", input={"meal": meal.meal_name}, output=log.output or (log.tool_error.model_dump() if log.tool_error else None), latency_ms=log.latency_ms)
                if not log.ok:
                    trace.degraded.append(f"log_meal: {log.tool_error.code}")
        if "health_question" in intent.intent or intent.requires_rag:
            # chained: the meal analysis result feeds the knowledge query
            query = message
            if meal is not None:
                query = f"{message}\nMeal: {meal.meal_name}; {meal.estimated_calories} kcal; observations: {', '.join(meal.health_observations)}"
            rec = await self.tools.call("knowledge", "retrieve_knowledge", {"query": query, "top_k": self.top_k})
            trace.tool_calls.append(rec)
            spans.add("tool:retrieve_knowledge", "tool", input={"query": query}, output=rec.output or (rec.tool_error.model_dump() if rec.tool_error else None), latency_ms=rec.latency_ms)
            if rec.ok:
                try:
                    context = RetrievedContext.model_validate(rec.output)
                    trace.retrieved_docs = context.documents
                except Exception as e:
                    trace.degraded.append(f"retrieve_knowledge: invalid output ({str(e)[:80]})")
            else:
                trace.degraded.append(f"retrieve_knowledge: {rec.tool_error.code} — {rec.tool_error.message}")

        # 3. compose (structured + repair) --------------------------------
        docs_text = "\n".join(f"[{d.doc_id}] {d.title}: {d.snippet}" for d in (context.documents if context else [])) or "(none retrieved)"
        meal_text = meal.model_dump_json() if meal else "(no meal in this message)"
        degraded_text = "; ".join(trace.degraded) or "none"
        user = (f"CONVERSATION SO FAR:\n{history}\n\nCURRENT MESSAGE:\n{message}\n\nINTENT: {intent.model_dump_json()}\n\n"
                f"MEAL ANALYSIS (from tool): {meal_text}\n\nRETRIEVED DOCUMENTS:\n{docs_text}\n\n"
                f"DEGRADED STEPS (tell the user briefly if it affects the answer): {degraded_text}")
        res = await call_structured(self.llm, "compose", COMPOSE_SYSTEM, user, FinalResponse)
        absorb(res)
        spans.add("compose", "llm", input={"meal": bool(meal), "docs": len(trace.retrieved_docs)},
                  output=res.value.model_dump() if res.ok else res.error.model_dump(), latency_ms=res.results[-1].latency_ms if res.results else 0)
        if not res.ok:
            trace.typed_error = res.error
            return self._finish(session, trace, spans, usage, turn_id, meal, None)
        response: FinalResponse = res.value
        if context:                                                   # references must be real retrieved ids
            valid = {d.doc_id for d in context.documents}
            response.references = [r for r in response.references if r in valid]

        # 4. guardrail: judge -> rewrite -> judge ------------------------
        jres = await judge(self.llm, message, response)
        absorb(jres)
        review: SafetyReview = jres.value if jres.ok else SafetyReview(safe=False, reason="judge unavailable — failing closed", requires_rewrite=True)
        trace.guardrail = review
        spans.add("guardrail_judge", "llm", input=response.answer[:200], output=review.model_dump(), latency_ms=jres.results[-1].latency_ms if jres.results else 0)
        if not review.safe or review.requires_rewrite:
            rres = await rewrite(self.llm, message, response, review)
            absorb(rres)
            trace.rewrite_applied = True
            if rres.ok:
                candidate: FinalResponse = rres.value
                jres2 = await judge(self.llm, message, candidate)
                absorb(jres2)
                review2: SafetyReview = jres2.value if jres2.ok else SafetyReview(safe=False, reason="judge unavailable", requires_rewrite=True)
                trace.rewrite_review = review2
                spans.add("guardrail_rewrite", "llm", input=review.reason, output=review2.model_dump(), latency_ms=rres.results[-1].latency_ms if rres.results else 0)
                response = candidate if review2.safe else safe_fallback(candidate)
            else:
                trace.degraded.append("rewrite failed — safe fallback used")
                response = safe_fallback(response)

        trace.final_response = response
        return self._finish(session, trace, spans, usage, turn_id, meal, response)

    # ------------------------------------------------------------------ finish
    def _finish(self, session: Session, trace: ReplayTrace, spans: SpanRecorder, usage: Usage, turn_id: int,
                meal: MealAnalysis | None, response: FinalResponse | None) -> ChatResponse:
        trace.usage = usage
        trace.latency_ms = spans.elapsed_ms()
        trace.spans = spans.spans
        answer_text = response.answer if response else f"[error: {trace.typed_error.error}]"
        session.turns.append(Turn(turn_id=turn_id, user_message=trace.user_message, assistant_answer=answer_text,
                                  intent=list(trace.intent.intent) if trace.intent else [], meal=meal,
                                  references=list(response.references) if response else []))
        if meal:
            session.meals.append(meal)
        for rec in trace.tool_calls:
            session.tool_outputs.append({"turn_id": turn_id, "tool": rec.tool, "ok": rec.ok,
                                         "output": rec.output if rec.ok else (rec.tool_error.model_dump() if rec.tool_error else None)})
        try:
            self.traces.save(trace)
        except Exception as e:  # tracing must never break a turn
            logger.warning("trace save failed: %s", e)
        return ChatResponse(session_id=session.session_id, turn_id=turn_id, trace_id=trace.trace_id, intent=trace.intent,
                            meal_analysis=meal, response=response, error=trace.typed_error, degraded=trace.degraded,
                            guardrail=trace.guardrail, rewrite_applied=trace.rewrite_applied, usage=usage, latency_ms=trace.latency_ms)
