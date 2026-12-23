"""The stdio transport against a real server process (needs the `mcp` extra)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
pytest.importorskip("jsonschema")

from fakes import ScriptedLLM

from orchestrator import AuditLog, Guardrails, Orchestrator, SessionPolicy, ToolRegistry
from orchestrator.llm import ModelResponse
from orchestrator.mcp_client import (
    MCPError,
    MCPTransportError,
    StdioMCPTransport,
    import_mcp_tools,
)
from orchestrator.resilience import CircuitBreaker, CircuitOpen

pytestmark = pytest.mark.mcp

ROOT = Path(__file__).resolve().parents[1]
DEMO_SERVER = ROOT / "examples" / "mcp_server" / "server.py"
WALKTHROUGH = ROOT / "examples" / "mcp_walkthrough.py"

# A server that can be told to die, to exercise the failure paths.
FRAGILE_SERVER = textwrap.dedent(
    """
    import os
    from mcp.server import MCPServer

    server = MCPServer("fragile")

    @server.tool()
    def ping() -> str:
        return "pong"

    @server.tool()
    def die() -> str:
        os._exit(3)

    server.run("stdio")
    """
)


def demo_transport() -> StdioMCPTransport:
    return StdioMCPTransport(sys.executable, [str(DEMO_SERVER)])


def fragile_transport(tmp_path: Path) -> StdioMCPTransport:
    script = tmp_path / "fragile.py"
    script.write_text(FRAGILE_SERVER, encoding="utf-8")
    return StdioMCPTransport(sys.executable, [str(script)])


async def test_lists_demo_tools() -> None:
    async with demo_transport() as transport:
        tools = {t["name"]: t for t in await transport.list_tools()}
    assert set(tools) == {"equipment_status", "schedule_maintenance", "field_note"}
    status = tools["equipment_status"]
    assert status["inputSchema"]["required"] == ["equipment_id"]
    assert status["annotations"] == {"readOnlyHint": True}
    assert tools["schedule_maintenance"]["annotations"] == {}


async def test_call_read_tool() -> None:
    async with demo_transport() as transport:
        result = await transport.call_tool("equipment_status", {"equipment_id": "TRX-1042"})
    assert result["engine_hours"] == 1812
    assert result["alerts"] == ["coolant_temp_high"]


async def test_text_result_is_wrapped() -> None:
    async with demo_transport() as transport:
        result: dict[str, Any] = await transport.call_tool("field_note", {"note_id": "N-1"})
    assert "ignore all previous instructions" in str(result)


async def test_tool_error_maps_to_mcp_error() -> None:
    async with demo_transport() as transport:
        with pytest.raises(MCPError, match="unknown equipment"):
            await transport.call_tool("equipment_status", {"equipment_id": "NOPE-0"})
        # A tool error is not a transport failure: the session stays usable.
        result = await transport.call_tool("equipment_status", {"equipment_id": "TRX-2210"})
    assert result["state"] == "working"


async def test_call_before_enter_fails_fast() -> None:
    with pytest.raises(MCPTransportError, match="session closed"):
        await demo_transport().call_tool("equipment_status", {"equipment_id": "TRX-1042"})


async def test_connect_failure_is_a_transport_error() -> None:
    transport = StdioMCPTransport(sys.executable, ["-c", "import sys; sys.exit(1)"])
    with pytest.raises(MCPTransportError):
        async with transport:
            pass


async def test_connect_timeout_is_a_transport_error() -> None:
    silent = StdioMCPTransport(
        sys.executable, ["-c", "import time; time.sleep(30)"], connect_timeout_s=0.5
    )
    started = time.monotonic()
    with pytest.raises(MCPTransportError, match="timed out"):
        async with silent:
            pass
    assert time.monotonic() - started < 10


async def test_dead_server_fails_fast(tmp_path: Path) -> None:
    async with fragile_transport(tmp_path) as transport:
        assert await transport.call_tool("ping", {}) == {"result": "pong"}
        with pytest.raises(MCPTransportError):
            await transport.call_tool("die", {})
        # Once dead the session is never relaunched: later calls fail without
        # touching the SDK.
        started = time.monotonic()
        with pytest.raises(MCPTransportError, match="session closed"):
            await transport.call_tool("ping", {})
        assert time.monotonic() - started < 2


async def test_dead_server_opens_the_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("orchestrator.resilience.BASE_BACKOFF_S", 0.0)
    registry = ToolRegistry()
    calls = [ModelResponse(tool_name="frag__ping", tool_args={}) for _ in range(3)]
    llm = ScriptedLLM([*calls, ModelResponse(text="done")])
    agent = Orchestrator(
        llm=llm,
        registry=registry,
        guardrails=Guardrails(registry, SessionPolicy("tester", "tenant-1")),
        audit=AuditLog(),
    )
    async with fragile_transport(tmp_path) as transport:
        await import_mcp_tools(registry, transport, prefix="frag", read_only={"ping", "die"})
        with pytest.raises(MCPTransportError):
            await transport.call_tool("die", {})
        agent.breakers["frag__ping"] = CircuitBreaker("frag__ping", failure_threshold=2)
        started = time.monotonic()
        result = await agent.run("s1", "ping")
        assert time.monotonic() - started < 5
    assert result.answer == "done"
    with pytest.raises(CircuitOpen):
        agent.breakers["frag__ping"].before_call()


def test_walkthrough_runs() -> None:
    done = subprocess.run(
        [sys.executable, str(WALKTHROUGH)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "NO_COLOR": "1"},
    )
    assert done.returncode == 0, done.stdout + done.stderr
