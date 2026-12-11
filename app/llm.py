"""Gemini client (REST, JSON mode) with timeouts and retries, plus the tiny
interface the orchestrator depends on so tests can inject a mock."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Awaitable, Callable, Protocol

import httpx

logger = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0.10"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "0.40"))


class LLMError(Exception):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LLMResult:
    def __init__(self, text: str, tokens_in: int = 0, tokens_out: int = 0, latency_ms: int = 0, model: str = ""):
        self.text = text
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.latency_ms = latency_ms
        self.model = model

    @property
    def cost_usd(self) -> float:
        return round(self.tokens_in / 1e6 * PRICE_IN_PER_M + self.tokens_out / 1e6 * PRICE_OUT_PER_M, 6)


class LLM(Protocol):
    async def complete_json(self, purpose: str, system: str, user: str, temperature: float = 0.0) -> LLMResult: ...


class GeminiLLM:
    """JSON-mode completions. `purpose` is only for tracing/mocking."""

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_s: float = 25.0,
                 max_attempts: int = 3, thinking_budget: int = 0, thinking_level: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        # Primary key + optional fallbacks (GEMINI_API_KEYS="k1,k2"): a 429 quota
        # error on one key fails over to the next instead of failing the turn.
        keys = [k.strip() for k in (api_key or os.getenv("GEMINI_API_KEY", "")).split(",") if k.strip()]
        keys += [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip() and k.strip() not in keys]
        if not keys:
            raise LLMError("GEMINI_API_KEY is not set")
        self.keys = keys
        self.api_key = keys[0]
        self._key_index = 0
        self.model = model or DEFAULT_MODEL
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level if thinking_level is not None else os.getenv("GEMINI_THINKING_LEVEL", "").strip() or None
        self._client = httpx.AsyncClient(base_url=GEMINI_BASE, timeout=httpx.Timeout(timeout_s, connect=5.0),
                                         headers={"Content-Type": "application/json"}, transport=transport)

    def thinking_config(self) -> dict[str, Any] | None:
        """Gemini 2.x takes `thinkingBudget` (0 = off). Gemini 3+ uses `thinkingLevel`
        instead (thinking cannot be fully disabled there, and sending a budget of 0
        is not the documented control), so for those models only an explicit
        GEMINI_THINKING_LEVEL is sent and otherwise the model default applies."""
        if self.model.startswith("gemini-2"):
            return {"thinkingBudget": self.thinking_budget}
        if self.thinking_level:
            return {"thinkingLevel": self.thinking_level}
        return None

    def _rotate_key(self) -> bool:
        if self._key_index + 1 >= len(self.keys):
            return False
        self._key_index += 1
        self.api_key = self.keys[self._key_index]
        logger.warning("Gemini quota hit — switching to fallback API key #%d", self._key_index + 1)
        return True

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete_json(self, purpose: str, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        generation: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        }
        thinking = self.thinking_config()
        if thinking:
            generation["thinkingConfig"] = thinking
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": generation,
        }
        last: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = await self._client.post(f"/v1beta/models/{self.model}:generateContent", json=payload,
                                               headers={"x-goog-api-key": self.api_key})
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = LLMError(f"{purpose}: transport error: {e}", retryable=True)
                logger.warning("LLM %s attempt %d transport error: %s", purpose, attempt, e)
                await asyncio.sleep(0.5 * attempt)
                continue
            latency = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    text = "".join(
                        p.get("text", "") for c in data.get("candidates") or [] for p in (c.get("content") or {}).get("parts") or []
                        if not p.get("thought")
                    ).strip()
                    usage = data.get("usageMetadata") or {}
                except (ValueError, AttributeError, TypeError) as e:   # a 200 with a body that is not the documented shape
                    last = LLMError(f"{purpose}: malformed 200 response: {e}", 200, retryable=True)
                    logger.warning("LLM %s attempt %d: %s", purpose, attempt, last)
                    await asyncio.sleep(0.5 * attempt)
                    continue
                return LLMResult(text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0), latency, self.model)
            retryable = resp.status_code in (429, 500, 502, 503, 504)
            last = LLMError(f"{purpose}: HTTP {resp.status_code}: {resp.text[:200]}", resp.status_code, retryable)
            logger.warning("LLM %s attempt %d failed: %s", purpose, attempt, last)
            if not retryable:
                break
            if resp.status_code == 429 and self._rotate_key():
                continue                                   # same attempt budget, different key
            await asyncio.sleep(0.8 * attempt)
        raise last or LLMError(f"{purpose}: unknown failure")


class ScriptedLLM:
    """Deterministic stand-in for tests: `responder(purpose, system, user) -> str | Exception`."""

    def __init__(self, responder: Callable[[str, str, str], Any]):
        self.responder = responder
        self.calls: list[dict[str, str]] = []
        self.disabled = False

    async def complete_json(self, purpose: str, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        if self.disabled:
            raise AssertionError(f"LLM must not be called during replay (purpose={purpose})")
        self.calls.append({"purpose": purpose, "system": system, "user": user})
        out = self.responder(purpose, system, user)
        if isinstance(out, Awaitable):
            out = await out
        if isinstance(out, Exception):
            raise out
        if not isinstance(out, str):
            out = json.dumps(out)
        return LLMResult(out, tokens_in=len(user) // 4, tokens_out=len(out) // 4, latency_ms=1, model="scripted")
