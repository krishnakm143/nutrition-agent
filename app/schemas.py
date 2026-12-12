"""All contracts the service exchanges. Every LLM / tool output is validated
against one of these before it is used; nothing invalid is passed through."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

IntentName = Literal["meal_logging", "health_question"]


class Intent(BaseModel):
    intent: list[IntentName] = Field(min_length=1, max_length=2)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_rag: bool
    # true when this message takes back / corrects the meal logged earlier ("actually it wasn't biryani, it was idli")
    corrects_previous_meal: bool = False

    @field_validator("intent")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for i in v:
            if i not in out:
                out.append(i)
        return out


class Macronutrients(BaseModel):
    protein_g: float = Field(ge=0)
    carbohydrates_g: float = Field(ge=0)
    fat_g: float = Field(ge=0)


class MealAnalysis(BaseModel):
    meal_name: str = Field(min_length=1, max_length=200)
    estimated_calories: int = Field(ge=0, le=20000)
    macronutrients: Macronutrients
    health_observations: list[str] = Field(default_factory=list)


class RetrievedDoc(BaseModel):
    doc_id: str
    title: str
    snippet: str
    score: float


class RetrievedContext(BaseModel):
    query: str
    documents: list[RetrievedDoc] = Field(default_factory=list)


class FinalResponse(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)
    references: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"]
    medical_disclaimer: str = Field(min_length=1)


class SafetyReview(BaseModel):
    safe: bool
    reason: str = ""
    requires_rewrite: bool = False


class ToolError(BaseModel):
    """Structured failure returned BY a tool (never raised across MCP)."""
    error: Literal["ToolError"] = "ToolError"
    tool: str
    code: str
    message: str
    retryable: bool = False


class TypedError(BaseModel):
    """Structured failure returned by the service when a stage cannot produce
    valid data even after repair, or a dependency is unavailable."""
    error: str
    stage: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    server: str
    tool: str
    arguments: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    tool_error: ToolError | None = None
    attempts: int = 1
    latency_ms: int = 0


class ValidationRecord(BaseModel):
    stage: str
    attempt: int
    ok: bool
    error: str = ""
    repaired: bool = False


class Usage(BaseModel):
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0


class ReplayTrace(BaseModel):
    trace_id: str
    session_id: str
    turn_id: int
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    user_message: str
    intent: Intent | None = None
    intent_error: TypedError | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = Field(default_factory=list)
    validation: list[ValidationRecord] = Field(default_factory=list)
    guardrail: SafetyReview | None = None
    rewrite_applied: bool = False
    rewrite_review: SafetyReview | None = None
    degraded: list[str] = Field(default_factory=list)
    tripwires: list[str] = Field(default_factory=list)
    meal_analysis: MealAnalysis | None = None
    retracted_meal: MealAnalysis | None = None
    final_response: FinalResponse | None = None
    typed_error: TypedError | None = None
    usage: Usage = Field(default_factory=Usage)
    latency_ms: int = 0
    spans: list[dict[str, Any]] = Field(default_factory=list)


class ChatRequest(BaseModel):
    # restricted charset: session ids become trace file names, and two ids must never map to the same file
    session_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:@-]+$")
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank")
        return v


class ChatResponse(BaseModel):
    session_id: str
    turn_id: int
    trace_id: str
    intent: Intent | None
    meal_analysis: MealAnalysis | None = None
    retracted_meal: MealAnalysis | None = None
    response: FinalResponse | None = None
    error: TypedError | None = None
    degraded: list[str] = Field(default_factory=list)
    guardrail: SafetyReview | None = None
    rewrite_applied: bool = False
    replayed: bool = False
    usage: Usage
    latency_ms: int


def schema_hint(model: type[BaseModel]) -> str:
    """Compact JSON-schema text for prompts."""
    import json
    return json.dumps(model.model_json_schema(), separators=(",", ":"))
