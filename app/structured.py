"""Structured output with one repair round: parse -> validate against the
schema -> on failure re-prompt with the *actual* validation error -> retry
once -> typed error. Invalid data never leaves this function."""
from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm import LLM, LLMError, LLMResult
from .schemas import TypedError, ValidationRecord, schema_hint

T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    if t.startswith("{") or t.startswith("["):
        return t
    m = re.search(r"\{.*\}", t, flags=re.S)
    return m.group(0) if m else t


def parse_model(model: type[T], text: str) -> T:
    return model.model_validate(json.loads(_extract_json(text)))


class StructuredResult:
    def __init__(self, value=None, error: TypedError | None = None, records=None, results=None):
        self.value = value
        self.error = error
        self.records: list[ValidationRecord] = records or []
        self.results: list[LLMResult] = results or []

    @property
    def ok(self) -> bool:
        return self.error is None


async def call_structured(llm: LLM, purpose: str, system: str, user: str, model: type[T],
                          max_repairs: int = 1) -> StructuredResult:
    """One LLM call validated against `model`; on failure, one repair call that
    quotes the exact error and the bad output; then a TypedError."""
    records: list[ValidationRecord] = []
    results: list[LLMResult] = []
    system_full = f"{system}\n\nReturn ONLY a JSON object matching this JSON schema:\n{schema_hint(model)}"
    prompt = user
    last_err = ""
    for attempt in range(1, max_repairs + 2):
        try:
            res = await llm.complete_json(purpose if attempt == 1 else f"{purpose}_repair", system_full, prompt)
        except Exception as e:  # noqa: BLE001 - any client failure (not only LLMError) must become a TypedError, never a 500
            retryable = e.retryable if isinstance(e, LLMError) else isinstance(e, (TimeoutError, ConnectionError))
            records.append(ValidationRecord(stage=purpose, attempt=attempt, ok=False, error=f"llm: {type(e).__name__}: {e}"[:600]))
            return StructuredResult(error=TypedError(error="LLMUnavailable", stage=purpose, message=str(e)[:300] or type(e).__name__,
                                                     details={"retryable": retryable}), records=records, results=results)
        results.append(res)
        try:
            value = parse_model(model, res.text)
            records.append(ValidationRecord(stage=purpose, attempt=attempt, ok=True, repaired=attempt > 1))
            return StructuredResult(value=value, records=records, results=results)
        except (ValidationError, ValueError, RecursionError) as e:   # RecursionError: absurdly nested JSON
            last_err = str(e)[:1200]
            records.append(ValidationRecord(stage=purpose, attempt=attempt, ok=False, error=last_err))
            prompt = (f"{user}\n\nYour previous output was INVALID and was rejected by the schema validator.\n"
                      f"Validation error:\n{last_err}\n\nPrevious output:\n{res.text[:1500]}\n\n"
                      f"Fix it and return ONLY a JSON object that satisfies the schema.")
    return StructuredResult(error=TypedError(error="SchemaValidationFailed", stage=purpose,
                                             message="output did not validate after repair",
                                             details={"last_error": last_err}), records=records, results=results)
