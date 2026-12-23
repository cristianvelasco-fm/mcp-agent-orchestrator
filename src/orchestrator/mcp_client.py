"""Thin MCP client adapter.

Tools can live in-process (registered executors) or behind MCP servers.
This adapter exposes a remote MCP tool with the same Executor signature the
registry expects, so the orchestrator does not care where a tool runs.

The wire protocol (initialize / tools-list / tools-call over stdio or HTTP)
is intentionally abstracted behind `MCPTransport`; production uses the
reference SDK transport, tests use an in-memory fake.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from .resilience import RetryableError
from .tools.schemas import StrictArgs


class MCPTransport(Protocol):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...
    async def list_tools(self) -> list[dict[str, Any]]: ...


class MCPError(Exception):
    """The tool ran and reported an error. Non-retryable: the same call fails again."""


class MCPProtocolError(MCPError):
    """The server's answer violated the protocol (e.g. an invalid result). Non-retryable."""


class MCPTransportError(RetryableError):
    """The channel failed: process died, EOF or connect timeout. Retry-eligible."""


def mcp_executor(
    transport: MCPTransport, remote_name: str
) -> Callable[[StrictArgs], Awaitable[dict[str, Any]]]:
    """Wrap a remote MCP tool as a registry executor.

    Validation still happens locally against our Pydantic schema before this
    executor is ever invoked; the remote server revalidates on its side.
    """

    async def _execute(args: StrictArgs) -> dict[str, Any]:
        result = await transport.call_tool(remote_name, args.model_dump(mode="json"))
        if result.get("isError"):
            raise MCPError(str(result.get("content")))
        return result

    return _execute
