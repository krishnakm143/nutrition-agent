"""One replayable trace per turn: intent, tool calls, retrieved docs,
validation/repair records, guardrail verdicts, tokens, cost, latency.
Stored as JSONL per session (source of truth for replay()); optionally
mirrored to LangSmith when LANGSMITH_API_KEY is set."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .schemas import ReplayTrace

logger = logging.getLogger(__name__)


class TraceStore:
    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory or os.getenv("TRACE_DIR", "data/traces"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self._langsmith = None
        if os.getenv("LANGSMITH_API_KEY"):
            try:
                from langsmith import Client  # type: ignore
                self._langsmith = Client()
                logger.info("LangSmith export enabled (project %s)", os.getenv("LANGSMITH_PROJECT", "default"))
            except Exception as e:  # pragma: no cover
                logger.warning("LangSmith unavailable: %s", e)

    def path(self, session_id: str) -> Path:
        """One file per session. Ids that need sanitising get a short hash of the
        raw id, so 'a/b' and 'a_b' never share a file (or each other's replays)."""
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)[:100]
        if safe != session_id:
            safe = f"{safe}-{hashlib.sha256(session_id.encode()).hexdigest()[:12]}"
        return self.dir / f"{safe}.jsonl"

    def save(self, trace: ReplayTrace) -> None:
        with self.path(trace.session_id).open("a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
        self._export(trace)

    def load(self, session_id: str, turn_id: int) -> ReplayTrace | None:
        p = self.path(session_id)
        if not p.exists():
            return None
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = ReplayTrace.model_validate_json(line)
            if t.turn_id == turn_id and t.session_id == session_id:
                return t
        return None

    def list(self, session_id: str) -> list[ReplayTrace]:
        p = self.path(session_id)
        if not p.exists():
            return []
        traces = (ReplayTrace.model_validate_json(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        return [t for t in traces if t.session_id == session_id]

    def _export(self, trace: ReplayTrace) -> None:
        if not self._langsmith:
            return
        try:  # one parent run per turn, one child per span — best effort, never blocks the turn
            from datetime import datetime, timezone
            parent_id = uuid.uuid4()
            now = datetime.now(timezone.utc)
            self._langsmith.create_run(
                id=parent_id, name=f"turn_{trace.turn_id}", run_type="chain",
                inputs={"message": trace.user_message, "session_id": trace.session_id},
                outputs={"response": trace.final_response.model_dump() if trace.final_response else None,
                         "typed_error": trace.typed_error.model_dump() if trace.typed_error else None,
                         "guardrail": trace.guardrail.model_dump() if trace.guardrail else None},
                extra={"usage": trace.usage.model_dump(), "latency_ms": trace.latency_ms, "intent": trace.intent.model_dump() if trace.intent else None},
                project_name=os.getenv("LANGSMITH_PROJECT", "nutrition-agent"), start_time=now, end_time=now,
            )
            for span in trace.spans:
                self._langsmith.create_run(
                    name=span.get("step", "span"), run_type="tool" if span.get("kind") == "tool" else "llm",
                    inputs=span.get("input", {}), outputs=span.get("output", {}), parent_run_id=parent_id,
                    extra={"latency_ms": span.get("latency_ms", 0)}, project_name=os.getenv("LANGSMITH_PROJECT", "nutrition-agent"),
                    start_time=now, end_time=now,
                )
        except Exception as e:  # pragma: no cover
            logger.warning("LangSmith export failed: %s", e)


class SpanRecorder:
    """Collects spans for the current turn."""

    def __init__(self):
        self.spans: list[dict[str, Any]] = []
        self.t0 = time.perf_counter()

    def add(self, step: str, kind: str, input: Any = None, output: Any = None, latency_ms: int = 0, **extra) -> None:
        self.spans.append({"step": step, "kind": kind, "t_ms": int((time.perf_counter() - self.t0) * 1000),
                           "input": _jsonable(input), "output": _jsonable(output), "latency_ms": latency_ms, **extra})

    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)


def _jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except TypeError:
        if hasattr(x, "model_dump"):
            return x.model_dump()
        return str(x)
