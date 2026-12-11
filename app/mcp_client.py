"""MCP client: the orchestrator only ever talks to tools through MCP stdio
sessions (one subprocess per server). Every call has a timeout and one retry;
transport failures become a ToolError so a single failure never crashes the
session."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .schemas import ToolCallRecord, ToolError

logger = logging.getLogger(__name__)

SERVERS = {
    "meal": ["-m", "mcp_servers.meal_server"],
    "knowledge": ["-m", "mcp_servers.knowledge_server"],
}


class MCPToolRunner:
    def __init__(self, timeout_s: float = 20.0, max_attempts: int = 2, env: dict[str, str] | None = None, cwd: str | None = None,
                 init_timeout_s: float = 180.0):
        self.timeout_s = timeout_s
        self.init_timeout_s = init_timeout_s          # server start-up may build an index / download a model
        self.max_attempts = max_attempts
        self.env = {**os.environ, **(env or {})}
        self.cwd = cwd or os.getcwd()
        self._conns: dict[str, tuple[asyncio.Task, asyncio.Event]] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._locks: dict[str, asyncio.Lock] = {name: asyncio.Lock() for name in SERVERS}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def _session(self, server: str) -> ClientSession:
        """Each server connection lives in its own task that owns the anyio
        cancel scopes (stdio_client / ClientSession contexts must be entered
        and exited by the same task); callers just use the session object."""
        if server in self._sessions:
            return self._sessions[server]
        params = StdioServerParameters(command=sys.executable, args=SERVERS[server], env=self.env, cwd=self.cwd)
        ready, stop = asyncio.Event(), asyncio.Event()
        holder: dict[str, Any] = {}

        async def runner():
            try:
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        holder["session"] = session
                        ready.set()
                        await stop.wait()
            except BaseException as e:  # noqa: BLE001 - surfaced to the caller below
                holder["error"] = e
                ready.set()

        task = asyncio.create_task(runner(), name=f"mcp-{server}")
        try:
            await asyncio.wait_for(ready.wait(), timeout=self.init_timeout_s)
        except asyncio.TimeoutError:
            stop.set()
            task.cancel()
            raise RuntimeError(f"MCP server '{server}' did not initialise within {self.init_timeout_s}s") from None
        if "error" in holder:
            raise RuntimeError(f"MCP server '{server}' failed to start: {holder['error']!r}")
        self._conns[server] = (task, stop)
        self._sessions[server] = holder["session"]
        logger.info("MCP server '%s' started", server)
        return holder["session"]

    async def _drop(self, server: str) -> None:
        self._sessions.pop(server, None)
        conn = self._conns.pop(server, None)
        if conn:
            task, stop = conn
            stop.set()
            try:
                await asyncio.wait_for(task, timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # pragma: no cover
                task.cancel()

    async def list_tools(self, server: str) -> list[str]:
        session = await self._session(server)
        res = await session.list_tools()
        return [t.name for t in res.tools]

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> ToolCallRecord:
        """Returns a ToolCallRecord: ok=True with `output`, or ok=False with a ToolError."""
        t0 = time.perf_counter()
        last_err: ToolError | None = None
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                async with self._locks[server]:
                    session = await self._session(server)
                    result = await asyncio.wait_for(session.call_tool(tool, arguments), timeout=self.timeout_s)
                payload = self._payload(result)
                if isinstance(payload, dict) and payload.get("error") == "ToolError":
                    err = ToolError.model_validate(payload)
                    if err.retryable and attempt < self.max_attempts:
                        last_err = err
                        continue
                    return ToolCallRecord(server=server, tool=tool, arguments=arguments, ok=False, tool_error=err,
                                          attempts=attempt, latency_ms=int((time.perf_counter() - t0) * 1000))
                if not isinstance(payload, dict):
                    return ToolCallRecord(server=server, tool=tool, arguments=arguments, ok=False, attempts=attempt,
                                          tool_error=ToolError(tool=tool, code="bad_output", message=f"non-object output: {str(payload)[:120]}"),
                                          latency_ms=int((time.perf_counter() - t0) * 1000))
                return ToolCallRecord(server=server, tool=tool, arguments=arguments, ok=True, output=payload,
                                      attempts=attempt, latency_ms=int((time.perf_counter() - t0) * 1000))
            except asyncio.TimeoutError:
                last_err = ToolError(tool=tool, code="timeout", message=f"no response within {self.timeout_s}s", retryable=True)
                await self._drop(server)
            except Exception as e:
                last_err = ToolError(tool=tool, code="transport", message=str(e)[:200], retryable=True)
                await self._drop(server)
            logger.warning("tool %s.%s attempt %d failed: %s", server, tool, attempt, last_err.message if last_err else "?")
        return ToolCallRecord(server=server, tool=tool, arguments=arguments, ok=False, tool_error=last_err, attempts=attempts,
                              latency_ms=int((time.perf_counter() - t0) * 1000))

    @staticmethod
    def _payload(result) -> Any:
        sc = getattr(result, "structuredContent", None)
        if isinstance(sc, dict):
            return sc.get("result", sc) if set(sc.keys()) == {"result"} else sc
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
        if getattr(result, "isError", False):
            return {"error": "ToolError", "tool": "?", "code": "server_error", "message": "tool reported an error"}
        return None

    async def close(self) -> None:
        for server in list(self._sessions):
            await self._drop(server)
