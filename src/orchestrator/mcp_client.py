"""MCP client adapter.

Tools can live in-process (registered executors) or behind MCP servers.
`import_mcp_tools` lists a server's tools and registers each one in the
registry, so a remote tool goes through exactly the same validate ->
authorize -> execute -> observe loop as a local one.

The wire protocol (initialize / tools-list / tools-call) is abstracted behind
`MCPTransport`; `StdioMCPTransport` implements it on the reference SDK and
tests use an in-memory fake. The SDK and `jsonschema` are optional extras
(`pip install mcp-agent-orchestrator[mcp]`) and are imported lazily.

Remote servers are untrusted: tools are WRITE unless the host lists them in
`read_only`, and the server's own annotations are recorded but never decide
policy (see ADR-0005).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Collection
from typing import Any, Protocol

from .audit import AuditLog
from .resilience import RetryableError
from .tools.registry import ToolRegistry, ToolSpec
from .tools.schemas import RemoteArgs, StrictArgs, ToolAccess

MAX_TOOL_NAME_LEN = 64  # the limit most model providers put on function names
MAX_DESCRIPTION_LEN = 1024
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class MCPTransport(Protocol):
    """What the orchestrator needs from an MCP connection.

    `list_tools` returns dicts with `name`, `description`, `inputSchema` and
    `annotations` (possibly empty). `call_tool` returns the result payload and
    raises `MCPError` when the server flags the call as failed.
    """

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

    Validation still happens locally against the tool's schema before this
    executor is ever invoked; the remote server revalidates on its side.
    """

    async def _execute(args: StrictArgs) -> dict[str, Any]:
        return await transport.call_tool(remote_name, args.model_dump(mode="json"))

    return _execute


async def import_mcp_tools(
    registry: ToolRegistry,
    transport: MCPTransport,
    *,
    prefix: str,
    read_only: Collection[str] = (),
    include: Collection[str] | None = None,
    audit: AuditLog | None = None,
) -> list[str]:
    """Register a server's tools in `registry` and return the registered names.

    Names become `<prefix>__<remote_name>` so two servers cannot collide and the
    origin of a tool is visible in every audit record. Every tool is WRITE
    unless its remote name is in `read_only`: the host decides what is safe to
    run without approval, never the server. The server's annotations are kept
    as hints for the audit trail only.
    """
    if not _NAME_RE.match(prefix):
        raise ValueError(f"invalid prefix {prefix!r}: use letters, digits, '_' and '-'")

    registered: list[str] = []
    for remote in await transport.list_tools():
        remote_name = str(remote["name"])
        if include is not None and remote_name not in include:
            continue
        name = f"{prefix}__{remote_name}"
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid remote tool name {remote_name!r}")
        if len(name) > MAX_TOOL_NAME_LEN:
            raise ValueError(f"tool name {name!r} exceeds {MAX_TOOL_NAME_LEN} characters")

        schema: dict[str, Any] = dict(remote.get("inputSchema") or {"type": "object"})
        _check_schema(name, schema)
        access = ToolAccess.READ if remote_name in read_only else ToolAccess.WRITE
        hints = dict(remote.get("annotations") or {})
        registry.add(
            ToolSpec(
                name=name,
                description=(remote.get("description") or "")[:MAX_DESCRIPTION_LEN],
                args_model=RemoteArgs,
                access=access,
                executor=mcp_executor(transport, remote_name),
                input_schema=schema,
                hints=hints,
            )
        )
        if audit is not None:
            audit.tool_imported(name, access.value, hints)
        registered.append(name)
    return registered


def _check_schema(name: str, schema: dict[str, Any]) -> None:
    # A server with a broken schema must fail at import, not mid-conversation.
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as e:
        raise ValueError(f"tool {name!r} has an invalid input schema: {e.message}") from e
