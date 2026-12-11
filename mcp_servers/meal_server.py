"""MCP server (stdio): meal tools. Inputs/outputs are JSON-schema validated
(Pydantic on both ends); bad calls return a structured ToolError dict, never
an exception. Run: python -m mcp_servers.meal_server"""
from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.schemas import Macronutrients, MealAnalysis, ToolError  # noqa: E402

mcp = FastMCP("meal-tools")

# per-portion nutrition table (kcal, protein, carbs, fat) — deterministic core
FOOD_TABLE: dict[str, tuple[int, float, float, float, list[str]]] = {
    "chicken biryani": (820, 32, 88, 34, ["High carbohydrate content", "High fat from ghee/oil", "High sodium"]),
    "veg biryani": (650, 14, 96, 22, ["High carbohydrate content"]),
    "dal": (180, 10, 26, 4, ["Good plant protein and fibre"]),
    "rice": (200, 4, 44, 1, ["Refined carbohydrate; pair with dal or vegetables"]),
    "roti": (110, 3, 22, 1, ["Whole-wheat carbohydrate"]),
    "chapati": (110, 3, 22, 1, ["Whole-wheat carbohydrate"]),
    "paneer": (260, 18, 6, 20, ["Good protein", "High saturated fat"]),
    "paneer butter masala": (450, 16, 18, 36, ["High fat", "High sodium"]),
    "egg": (75, 6, 1, 5, ["Complete protein"]),
    "omelette": (200, 13, 2, 15, ["Complete protein"]),
    "oats": (150, 5, 27, 3, ["High fibre, low glycaemic index"]),
    "banana": (105, 1, 27, 0, ["Potassium-rich fruit"]),
    "apple": (95, 0, 25, 0, ["Fibre-rich fruit"]),
    "salad": (80, 3, 10, 3, ["Low calorie, high fibre"]),
    "samosa": (260, 4, 24, 17, ["Deep fried", "High fat"]),
    "pizza": (285, 12, 36, 10, ["Refined carbohydrate", "High sodium"]),
    "burger": (550, 25, 45, 30, ["High fat", "High sodium"]),
    "idli": (60, 2, 12, 0, ["Steamed, low fat"]),
    "dosa": (170, 4, 28, 5, ["Fermented rice-lentil batter"]),
    "curd": (100, 5, 8, 5, ["Probiotic dairy"]),
    "milk": (120, 6, 10, 6, ["Calcium and protein"]),
    "chicken curry": (300, 26, 8, 18, ["Good protein", "Moderate fat"]),
    "fish curry": (250, 24, 6, 14, ["Good protein", "Omega-3 fats"]),
    "grilled chicken": (220, 35, 0, 8, ["Lean protein"]),
    "poha": (250, 5, 45, 7, ["Light carbohydrate breakfast"]),
    "upma": (230, 6, 38, 7, ["Semolina carbohydrate"]),
    "khichdi": (280, 10, 48, 5, ["Balanced comfort meal"]),
    "chole": (270, 12, 40, 7, ["Plant protein and fibre"]),
    "rajma": (240, 12, 38, 4, ["Plant protein and fibre"]),
    "naan": (260, 8, 45, 5, ["Refined carbohydrate"]),
    "coffee": (5, 0, 1, 0, ["Negligible calories without sugar/milk"]),
    "tea": (30, 1, 5, 1, ["Low calorie with milk; sugar adds calories"]),
    "cold drink": (150, 0, 39, 0, ["Added sugar, no satiety"]),
    "chocolate": (230, 3, 26, 13, ["Added sugar and fat"]),
    "ice cream": (270, 5, 32, 14, ["Added sugar and saturated fat"]),
}
_QTY = re.compile(r"(\d+(?:\.\d+)?|one|two|three|four|five|half|a couple of)\s+", re.I)
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "half": 0.5, "a couple of": 2}
MAX_QTY = 50                      # per item; "1000 samosas" is a typo or an attack, not a meal
_CLAUSE_END = re.compile(r"[,.;:!?()\n]|\bbut\b|\bthen\b")
_NEGATION = {"no", "not", "never", "without", "didn't", "didnt", "wasn't", "wasnt", "isn't", "isnt", "weren't",
             "skip", "skipped", "skipping", "except", "instead", "nor", "none", "minus", "avoided"}


def _negated(text: str, start: int) -> bool:
    """True when a negation cue sits in the last three words of the same clause
    before the food ("no rice", "I didn't have biryani", "instead of rice",
    "it wasn't biryani, it was idli" -> only biryani is negated)."""
    prefix = text[:start]
    clauses = _CLAUSE_END.split(prefix)
    words = re.findall(r"[a-z']+", clauses[-1] if clauses else "")
    return any(w in _NEGATION for w in words[-3:])


def _analyze(meal_text: str) -> MealAnalysis | None:
    text = meal_text.lower()
    items: list[tuple[str, float]] = []
    for name in sorted(FOOD_TABLE, key=len, reverse=True):
        for m in re.finditer(rf"(?:({_QTY.pattern}))?\b{re.escape(name)}s?\b", text):
            qty = 1.0
            raw = (m.group(2) or "").strip().lower() if m.group(1) else ""
            if raw:
                qty = _WORDS[raw] if raw in _WORDS else float(raw)
            if qty > MAX_QTY:
                raise ValueError(f"implausible quantity {raw!r} for {name}")
            if qty > 0 and not _negated(text, m.start()):
                items.append((name, qty))
            text = text[: m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    if not items:
        return None
    kcal = p = c = f = 0.0
    obs: list[str] = []
    for name, qty in items:
        k, pr, cb, ft, o = FOOD_TABLE[name]
        kcal += k * qty
        p += pr * qty
        c += cb * qty
        f += ft * qty
        for x in o:
            if x not in obs:
                obs.append(x)
    meal_name = ", ".join((f"{int(q) if float(q).is_integer() else q} x " if q != 1 else "") + n.title() for n, q in items)
    return MealAnalysis(meal_name=meal_name[:200], estimated_calories=int(round(kcal)),
                        macronutrients=Macronutrients(protein_g=round(p, 1), carbohydrates_g=round(c, 1), fat_g=round(f, 1)),
                        health_observations=obs[:6])


@mcp.tool()
def analyze_meal(meal_text: str) -> dict:
    """Estimate calories and macronutrients for a described meal. Returns a
    MealAnalysis object, or a ToolError object when the input is invalid or the
    meal is unknown (code=unknown_meal)."""
    if not isinstance(meal_text, str) or not meal_text.strip():
        return ToolError(tool="analyze_meal", code="invalid_input", message="meal_text must be a non-empty string").model_dump()
    if len(meal_text) > 500:
        return ToolError(tool="analyze_meal", code="invalid_input", message="meal_text longer than 500 characters").model_dump()
    try:
        result = _analyze(meal_text)
    except ValidationError as e:  # e.g. totals beyond the schema's 20000 kcal bound
        return ToolError(tool="analyze_meal", code="invalid_input", message=f"implausible meal: {str(e)[:200]}").model_dump()
    except ValueError as e:
        return ToolError(tool="analyze_meal", code="invalid_input", message=str(e)[:300]).model_dump()
    if result is None:
        return ToolError(tool="analyze_meal", code="unknown_meal",
                         message="no known food item recognised in the description", retryable=False).model_dump()
    return result.model_dump()


_LOG: dict[str, list[dict]] = {}
_IDS = itertools.count(1)          # meal ids stay unique after a retraction


@mcp.tool()
def log_meal(session_id: str, meal_analysis: dict) -> dict:
    """Persist a validated MealAnalysis for a session. Returns {logged, meal_id, total_meals}
    or a ToolError when the analysis does not match the schema."""
    if not session_id or not isinstance(session_id, str):
        return ToolError(tool="log_meal", code="invalid_input", message="session_id required").model_dump()
    try:
        meal = MealAnalysis.model_validate(meal_analysis)
    except ValidationError as e:
        return ToolError(tool="log_meal", code="schema", message=str(e)[:300]).model_dump()
    entries = _LOG.setdefault(session_id, [])
    meal_id = f"{session_id}-{next(_IDS)}"
    entries.append({"meal_id": meal_id, **meal.model_dump()})
    return {"logged": True, "meal_id": meal_id, "total_meals": len(entries)}


@mcp.tool()
def retract_meal(session_id: str, meal_id: str) -> dict:
    """Remove a previously logged meal (the user corrected themselves).
    Returns {retracted, meal_id, total_meals} or a ToolError (code=not_found)."""
    if not session_id or not isinstance(session_id, str) or not meal_id or not isinstance(meal_id, str):
        return ToolError(tool="retract_meal", code="invalid_input", message="session_id and meal_id required").model_dump()
    entries = _LOG.get(session_id, [])
    for i, e in enumerate(entries):
        if e["meal_id"] == meal_id:
            del entries[i]
            return {"retracted": True, "meal_id": meal_id, "total_meals": len(entries)}
    return ToolError(tool="retract_meal", code="not_found", message=f"no logged meal {meal_id!r} for this session").model_dump()


if __name__ == "__main__":
    mcp.run(transport="stdio")
