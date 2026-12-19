"""Graph tool that reaches the knowledge graph through an MCP client session.

The worker code is synchronous (LangGraph nodes), so each query opens a session,
calls ``query_graph`` and closes it inside ``anyio.run``. Two transports:

* in-memory: the server object runs in the same process (tests, default CLI);
* stdio: the server runs as a subprocess, as any external MCP host would run it.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from src.knowledge_graph.retriever import EvidencePath

SessionFactory = Callable[[], AbstractAsyncContextManager[ClientSession]]


def in_memory_sessions(server) -> SessionFactory:
    # The in-process server logs every request at INFO; keep the CLI output clean.
    logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)

    def factory():
        return create_connected_server_and_client_session(server._mcp_server)

    return factory


def stdio_sessions(
    command: str = sys.executable, args: list[str] | None = None, cwd: str | None = None
) -> SessionFactory:
    """Launch the server as a subprocess (default: this interpreter, ``-m src.mcp_server``)."""
    args = args if args is not None else ["-m", "src.mcp_server"]

    @asynccontextmanager
    async def factory() -> AsyncIterator[ClientSession]:
        parameters = StdioServerParameters(command=command, args=args, cwd=cwd)
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    return factory


def tool_payload(result) -> Any:
    if result.isError:
        message = " ".join(getattr(block, "text", "") for block in result.content)
        raise RuntimeError(f"MCP tool failed: {message}")
    if result.structuredContent is not None:
        return result.structuredContent.get("result", result.structuredContent)
    return json.loads(result.content[0].text)


def path_from_dict(data: dict[str, Any]) -> EvidencePath:
    return EvidencePath(**{**data, "path": tuple(data["path"])})


class McpGraphTool:
    def __init__(self, sessions: SessionFactory):
        self.sessions = sessions

    def call(self, tool: str, arguments: dict[str, Any]) -> Any:
        async def run():
            async with self.sessions() as session:
                return await session.call_tool(tool, arguments)

        # Decode outside the session so a tool error is raised as itself, not
        # wrapped in the task group's ExceptionGroup.
        return tool_payload(anyio.run(run))

    def query(
        self, items: list[str], context: list[str], hops: int, top_k: int
    ) -> list[EvidencePath]:
        rows = self.call(
            "query_graph", {"items": items, "context": context, "hops": hops, "top_k": top_k}
        )
        return [path_from_dict(row) for row in rows]
