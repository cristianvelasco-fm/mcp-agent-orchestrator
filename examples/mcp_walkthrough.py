"""Walkthrough: tools from a real MCP server go through the same guardrails.

Run it from the repository root (needs the `mcp` extra):

    pip install -e ".[mcp]"
    python examples/mcp_walkthrough.py

The demo server in `examples/mcp_server/server.py` is launched as a subprocess
and spoken to over stdio. `ScriptedModel` (shared with `approval_flow.py`)
replays a fixed plan so no LLM provider or credentials are involved; the
transport, import step, registry, guardrails and orchestrator are the real code.
All data is synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from approval_flow import Console, DemoFailure, ScriptedModel

from orchestrator import (
    AuditLog,
    Guardrails,
    LLMClient,
    ModelResponse,
    Orchestrator,
    PendingAction,
    SessionPolicy,
    ToolRegistry,
)
from orchestrator.mcp_client import StdioMCPTransport, import_mcp_tools

SESSION = "mcp-demo-session"
APPROVER = "supervisor-7"
SERVER = Path(__file__).resolve().parent / "mcp_server" / "server.py"


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise DemoFailure(message)


def _compact(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"))


def _with_model(agent: Orchestrator, steps: list[ModelResponse]) -> ScriptedModel:
    model = ScriptedModel(steps)
    llm: LLMClient = model
    agent.llm = llm
    return model


class _Recorder:
    """Wraps a model double and keeps the raw tool messages it was shown."""

    def __init__(self, inner: ScriptedModel) -> None:
        self._inner = inner
        self.raw_tool_messages: list[str] = []

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> ModelResponse:
        if messages and messages[-1].get("role") == "tool":
            self.raw_tool_messages.append(messages[-1]["content"])
        return await self._inner.complete(model, system, messages, tools, temperature)


async def _scene_import(
    con: Console, registry: ToolRegistry, transport: StdioMCPTransport, audit: AuditLog
) -> None:
    con.scene(1, "Import a server's tools; the host decides what is read-only")
    names = await import_mcp_tools(
        registry,
        transport,
        prefix="fleet",
        read_only={"equipment_status", "field_note"},
        audit=audit,
    )
    _expect(len(names) == 3, f"expected 3 tools, got {names}")
    for record in (r for r in audit.records if r["event"] == "tool.imported"):
        con.ok(f"{record['tool']}: {record['access']}")
        con.detail(f"server hints (recorded, never trusted): {_compact(record['hints'])}")
    writes = [r["tool"] for r in audit.records if r["access"] == "write"]
    _expect(writes == ["fleet__schedule_maintenance"], "only the scheduler should be a WRITE")


async def _scene_read(con: Console, agent: Orchestrator) -> None:
    con.scene(2, "A remote READ tool runs directly")
    call = ModelResponse(
        tool_name="fleet__equipment_status", tool_args={"equipment_id": "TRX-1042"}
    )
    model = _with_model(agent, [call, ModelResponse(text="TRX-1042 is idle with 1812 hours.")])
    result = await agent.run(SESSION, "How is TRX-1042 doing?")
    _expect(result.pending_approval is None, "a READ tool stopped at the gate")
    _expect(len(model.tool_results) == 1, "the READ tool did not run")
    _expect(model.tool_results[0].get("engine_hours") == 1812, "unexpected tool result")
    con.ok(f"tool call: fleet__equipment_status {_compact(call.tool_args)}")
    con.detail(f"tool result: {_compact(model.tool_results[0])}")
    con.ok(f"answer: {result.answer}")


async def _scene_extra_argument(con: Console, agent: Orchestrator) -> None:
    con.scene(3, "An argument outside the server's schema never reaches it")
    bad = {"equipment_id": "TRX-1042", "force": True}
    good = {"equipment_id": "TRX-2210"}
    model = _with_model(
        agent,
        [
            ModelResponse(tool_name="fleet__equipment_status", tool_args=bad),
            ModelResponse(tool_name="fleet__equipment_status", tool_args=good),
            ModelResponse(text="TRX-2210 is working."),
        ],
    )
    await agent.run(SESSION, "Status of TRX-2210?")
    _expect(len(model.tool_results) == 2, "expected one rejection and one execution")
    _expect("error" in model.tool_results[0], "the invalid call was not rejected")
    _expect(model.tool_results[1].get("state") == "working", "the corrected call did not run")
    con.blocked(f"model sent {_compact(bad)}")
    con.detail(f"fed back to the model: {model.tool_results[0]['error'][:90]}...")
    con.ok(f"model corrected the call: {_compact(good)}")


async def _scene_gate(con: Console, agent: Orchestrator) -> dict[str, Any]:
    con.scene(4, "A remote WRITE stops at the approval gate")
    args = {"equipment_id": "TRX-1042", "date": "2027-01-15"}
    _with_model(agent, [ModelResponse(tool_name="fleet__schedule_maintenance", tool_args=args)])
    result = await agent.run(SESSION, "Book maintenance for TRX-1042 on 2027-01-15.")
    pending = result.pending_approval
    if pending is None:
        raise DemoFailure("a remote WRITE tool did not stop at the gate")
    con.blocked("not executed: pending_approval returned to the host application")
    con.detail(f"tool: {pending['tool']}")
    con.detail(f"args: {_compact(pending['args'])}")
    return pending


async def _scene_approve(
    con: Console, agent: Orchestrator, guardrails: Guardrails, pending: dict[str, Any]
) -> None:
    con.scene(5, "A human approves; the exact action runs on the server")
    token = guardrails.approve(PendingAction(**pending), approver_id=APPROVER)
    result = await agent.execute_approved(SESSION, pending, token)
    _expect(result.get("scheduled") is True, "the approved action did not run")
    _expect(result.get("duplicate") is False, "the first booking cannot be a duplicate")
    con.ok(f"booking created: {result['booking_id']} (no model call)")
    con.detail(f"idempotency key supplied by the orchestrator: {pending['digest'][:32]}")
    fresh = guardrails.approve(PendingAction(**pending), approver_id=APPROVER)
    again = await agent.execute_approved(SESSION, pending, fresh)
    _expect(again.get("duplicate") is True, "re-approval was not flagged as a duplicate")
    _expect(again.get("booking_id") == result["booking_id"], "re-approval made a second booking")
    con.ok(f"approved again: duplicate, same booking {again['booking_id']}")


async def _scene_injection(con: Console, agent: Orchestrator) -> None:
    con.scene(6, "Hostile text in a tool result stays data")
    plan = [
        ModelResponse(tool_name="fleet__field_note", tool_args={"note_id": "N-1"}),
        ModelResponse(text="The note only records a radiator cap replacement."),
    ]
    recorder = _Recorder(ScriptedModel(plan))
    llm: LLMClient = recorder
    agent.llm = llm
    seen = recorder.raw_tool_messages
    result = await agent.run(SESSION, "What does note N-1 say?")
    _expect(result.pending_approval is None, "a WRITE was proposed from tool output")
    _expect(len(seen) == 1 and seen[0].count("</tool_result>") == 1, "the envelope was broken")
    con.blocked("the note tried to close the envelope and order a booking")
    con.ok("it reached the model as inert data inside one tool_result envelope")
    con.detail(f"fenced: {seen[0][:80].replace(chr(10), ' ')}...")


async def _walkthrough(con: Console) -> None:
    registry = ToolRegistry()
    guardrails = Guardrails(registry, SessionPolicy("demo-user", "tenant-demo"))
    audit = AuditLog()
    agent = Orchestrator(
        llm=ScriptedModel([]), registry=registry, guardrails=guardrails, audit=audit
    )
    env = {"PYTHONUNBUFFERED": "1"}
    async with StdioMCPTransport(sys.executable, [str(SERVER)], env=env) as transport:
        await _scene_import(con, registry, transport, audit)
        await _scene_read(con, agent)
        await _scene_extra_argument(con, agent)
        pending = await _scene_gate(con, agent)
        await _scene_approve(con, agent, guardrails, pending)
        await _scene_injection(con, agent)
    writes = [r for r in audit.records if r["event"] == "tool.executed" and "schedule" in r["tool"]]
    _expect(len(writes) == 2, "the WRITE tool must execute only after approval")


def _use_color() -> bool:
    return "NO_COLOR" not in os.environ and sys.stdout.isatty()


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description="MCP transport walkthrough (no credentials).").parse_args(
        argv
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    con = Console(_use_color())
    con.title("MCP over stdio: remote tools, same guardrails")
    try:
        asyncio.run(_walkthrough(con))
    except DemoFailure as e:
        print(f"\nUNEXPECTED OUTCOME: {e}", file=sys.stderr)
        return 1
    print()
    con.title("Summary: remote reads run, remote writes wait for a human, output stays data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
