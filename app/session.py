"""Multi-turn state: conversation history + tool outputs per session_id,
isolated across concurrent sessions (own lock, own dict entry)."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .schemas import MealAnalysis


@dataclass
class Turn:
    turn_id: int
    user_message: str
    assistant_answer: str
    intent: list[str]
    meal: MealAnalysis | None = None
    references: list[str] = field(default_factory=list)
    meal_id: str | None = None           # id returned by the meal server's log_meal
    retracted: bool = False              # the user later took this meal back


@dataclass
class Session:
    session_id: str
    turns: list[Turn] = field(default_factory=list)
    meals: list[MealAnalysis] = field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    created_at: float = field(default_factory=time.time)
    next_turn_id: int = 1

    def history_text(self, max_turns: int = 6) -> str:
        lines = []
        for t in self.turns[-max_turns:]:
            lines.append(f"User: {t.user_message}")
            if t.meal and t.retracted:
                lines.append(f"[meal retracted by the user: {t.meal.meal_name}]")
            elif t.meal:
                lines.append(f"[logged meal: {t.meal.meal_name}, {t.meal.estimated_calories} kcal]")
            lines.append(f"Assistant: {t.assistant_answer}")
        return "\n".join(lines) if lines else "(no previous turns)"

    def last_active_meal_turn(self) -> Turn | None:
        for t in reversed(self.turns):
            if t.meal is not None and not t.retracted:
                return t
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turns": [{"turn_id": t.turn_id, "user": t.user_message, "assistant": t.assistant_answer,
                       "intent": t.intent, "meal": t.meal.model_dump() if t.meal else None, "retracted": t.retracted}
                      for t in self.turns],
            "meals": [m.model_dump() for m in self.meals],
            "tool_outputs": self.tool_outputs[-20:],
        }


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._guard = asyncio.Lock()

    async def get_or_create(self, session_id: str) -> Session:
        async with self._guard:
            s = self._sessions.get(session_id)
            if s is None:
                s = Session(session_id=session_id)
                self._sessions[session_id] = s
            return s

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def __len__(self) -> int:
        return len(self._sessions)
