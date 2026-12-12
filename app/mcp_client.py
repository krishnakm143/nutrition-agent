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
from pydantic import ValidationError

from .schemas import ToolCallRecord, ToolError

logger = logging.getLogger(__name__)

SERVERS = {
    "meal": ["-m", "mcp_servers.meal_server"],
    "knowledge": ["-m", "mcp_servers.knowledge_server"],
}


class MCPToolRunner:
    def __init__(self, timeout_s: float = 20.0, max_attempts: int = 2, env: dict[str, str] | None = None, cwd: str | None = None,
                 init_timeout_s: float = 180.0, servers: dict[str, list[str]] | None = None):
        self.timeout_s = timeout_s
        self.init_timeout_s = init_timeout_s          # server start-up may build an index / download a model
        self.max_attempts = max_attempts
        self.env = {**os.environ, **(env or {})}
        self.cwd = cwd or os.getcwd()
        self.servers = dict(servers or SERVERS)
        self._conns: dict[str, tuple[asyncio.Task, asyncio.Event]] = {}
        self._sessions: dict[str, ClientSession] = {}
        # guards only (re)starting a server; calls on a live session run concurrently (MCP multiplexes by request id)
        self._start_locks: dict[str, asyncio.Lock] = {name: asyncio.Lock() for name in self.servers}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def _session(self, server: str) -> ClientSession:
        if server not in self.servers:
            raise KeyError(f"unknown MCP server '{server}'")
        if server in self._sessions:
            return self._sessions[server]
        async with self._start_locks[server]:
            if server in self._sessions:                 # another caller started it while we waited
                return self._sessions[server]
            return await self._start(server)

    async def _start(self, server: str) -> ClientSession:
        """Each server connection lives in its own task that owns the anyio
        cancel scopes (stdio_client / ClientSession contexts must be entered
        and exited by the same task); callers just use the session object."""
        params = StdioServerParameters(command=sys.executable, args=self.servers[server], env=self.env, cwd=self.cwd)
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

    async def _drop(self, server: str, session: ClientSession | None = None) -> None:
        """Stop a server connection. With `session`, only if it is still the live
        one: a caller whose old session died must not kill a fresh restart."""
        if session is not None and self._sessions.get(server) is not session:
            return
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

        def record(ok: bool, output: dict | None = None, err: ToolError | None = None) -> ToolCallRecord:
            return ToolCallRecord(server=server, tool=tool, arguments=arguments, ok=ok, output=output, tool_error=err,
                                  attempts=attempts, latency_ms=int((time.perf_counter() - t0) * 1000))

        if server not in self.servers:
            return record(False, err=ToolError(tool=tool, code="unknown_server", message=f"unknown MCP server '{server}'"))

        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            session: ClientSession | None = None
            try:
                session = await self._session(server)
                result = await asyncio.wait_for(session.call_tool(tool, arguments), timeout=self.timeout_s)
            except asyncio.TimeoutError:
                last_err = ToolError(tool=tool, code="timeout", message=f"no response within {self.timeout_s}s", retryable=True)
                await self._drop(server, session)
            except Exception as e:  # noqa: BLE001 - transport / start-up failure of the server process
                last_err = ToolError(tool=tool, code="transport", message=f"{type(e).__name__}: {str(e)[:200]}", retryable=True)
                await self._drop(server, session)
            else:
                # the server answered: from here on nothing restarts it, a bad answer is just a bad answer
                payload = self._payload(result, tool)
                if isinstance(payload, dict) and payload.get("error") == "ToolError":
                    try:
                        err = ToolError.model_validate({"tool": tool, **payload})
                    except ValidationError:
                        return record(False, err=ToolError(tool=tool, code="bad_output",
                                                           message=f"malformed ToolError: {json.dumps(payload)[:160]}"))
                    if err.retryable and attempt < self.max_attempts:
                        last_err = err
                        continue
                    return record(False, err=err)
                if not isinstance(payload, dict):
                    return record(False, err=ToolError(tool=tool, code="bad_output", message=f"non-object output: {str(payload)[:120]}"))
                return record(True, output=payload)
            logger.warning("tool %s.%s attempt %d failed: %s", server, tool, attempt, last_err.message if last_err else "?")
        return record(False, err=last_err)

    @staticmethod
    def _payload(result, tool: str = "?") -> Any:
        if getattr(result, "isError", False):        # the tool raised inside the server (FastMCP reports it as text)
            text = " ".join(getattr(i, "text", "") or "" for i in (getattr(result, "content", None) or []))
            return {"error": "ToolError", "tool": tool, "code": "server_error", "message": (text or "tool reported an error")[:300]}
        sc = getattr(result, "structuredContent", None)
        if isinstance(sc, dict):
            return sc.get("result", sc) if set(sc.keys()) == {"result"} else sc
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text:
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, RecursionError):
                    return text
        return None

    async def close(self) -> None:
        for server in list(self._sessions):
            await self._drop(server)
