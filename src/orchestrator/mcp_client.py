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

import asyncio
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol

from .audit import AuditLog
from .resilience import RetryableError
from .tools.registry import ToolRegistry, ToolSpec
from .tools.schemas import RemoteArgs, StrictArgs, ToolAccess

if TYPE_CHECKING:
    from mcp import Client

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


class StdioMCPTransport:
    """`MCPTransport` over a server subprocess, on the official SDK.

    Use it as an async context manager: entering launches the server and runs
    the handshake, leaving shuts the process down. A session that dies is not
    relaunched: restarting would silently lose server-side state and could
    repeat a write, so every later call raises `MCPTransportError` at once and
    the circuit breaker takes over.
    """

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        connect_timeout_s: float = 10.0,
    ) -> None:
        self._command = command
        self._args = list(args)
        self._env = dict(env) if env is not None else None
        self._connect_timeout_s = connect_timeout_s
        self._client: Client | None = None
        self._dead = True  # closed until the handshake succeeds

    async def __aenter__(self) -> StdioMCPTransport:
        try:
            from mcp import Client, StdioServerParameters
        except ImportError as e:
            raise ImportError(
                "The stdio transport needs the mcp package: install with "
                'pip install "mcp-agent-orchestrator[mcp]"'
            ) from e

        params = StdioServerParameters(command=self._command, args=self._args, env=self._env)
        client = Client(params)
        try:
            # asyncio.timeout (not wait_for) keeps entry and exit in one task,
            # which the SDK's task groups require.
            async with asyncio.timeout(self._connect_timeout_s):
                await client.__aenter__()
        except TimeoutError as e:
            raise MCPTransportError(
                f"connecting to '{self._command}' timed out after {self._connect_timeout_s}s"
            ) from e
        except Exception as e:
            raise MCPTransportError(f"could not connect to '{self._command}': {e}") from e
        self._client = client
        self._dead = False
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        client, self._client = self._client, None
        self._dead = True
        if client is not None:
            await client.__aexit__(exc_type, exc, tb)

    def _open_client(self) -> Client:
        if self._dead or self._client is None:
            raise MCPTransportError("session closed")
        return self._client

    async def list_tools(self) -> list[dict[str, Any]]:
        client = self._open_client()
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            page = await self._request(client.list_tools(cursor=cursor))
            for tool in page.tools:
                annotations = (
                    tool.annotations.model_dump(by_alias=True, exclude_none=True)
                    if tool.annotations is not None
                    else {}
                )
                tools.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                        "annotations": annotations,
                    }
                )
            cursor = page.next_cursor
            if cursor is None:
                return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        client = self._open_client()
        result = await self._request(client.call_tool(name, arguments))
        text = "\n".join(block.text for block in result.content if block.type == "text")
        if result.is_error:
            raise MCPError(text or f"tool '{name}' reported an error")
        if isinstance(result.structured_content, dict):
            return result.structured_content
        return {"text": text}

    async def _request(self, call: Awaitable[Any]) -> Any:
        """Await one SDK request and translate its failures into our typed errors."""
        from mcp import ConnectionClosedError, RequestTimeoutError
        from mcp import MCPError as SDKError
        from pydantic import ValidationError

        try:
            return await call
        except ValidationError as e:
            raise MCPProtocolError(f"invalid server response: {e}") from e
        except ConnectionClosedError as e:
            self._dead = True
            raise MCPTransportError(f"connection closed: {e}") from e
        except RequestTimeoutError as e:
            raise MCPTransportError(f"request timed out: {e}") from e
        except SDKError as e:
            raise MCPError(str(e)) from e
        except OSError as e:
            self._dead = True
            raise MCPTransportError(f"transport failure: {e}") from e
