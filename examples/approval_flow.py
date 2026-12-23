"""Walkthrough of the safety model: validation, the approval gate and the audit trail.

Run it from the repository root:

    python examples/approval_flow.py [--pace SECONDS]

`ScriptedModel` below stands in for a real LLM provider: it replays a fixed plan so
the demo is deterministic and needs no credentials, network access or API keys.
Everything else (registry, guardrails, orchestrator, audit log) is the real code.
All data is synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchestrator import (
    AuditLog,
    Guardrails,
    LLMClient,
    ModelResponse,
    Orchestrator,
    PendingAction,
    SessionPolicy,
    ToolRegistry,
    register_example_tools,
)
from orchestrator.guardrails import ApprovalRequired, unfence_tool_result

SESSION = "demo-session"
APPROVER = "supervisor-7"
TTL_SECONDS = 900


class DemoFailure(Exception):
    """The walkthrough produced an outcome the safety model should never allow."""


class ScriptedModel:
    """Replays a fixed plan, one response per call. Stands in for a real provider."""

    def __init__(self, steps: list[ModelResponse]) -> None:
        self._steps = list(steps)
        self.tool_results: list[dict[str, Any]] = []  # what the model saw after each call

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> ModelResponse:
        if messages and messages[-1].get("role") == "tool":
            self.tool_results.append(unfence_tool_result(messages[-1]["content"]))
        return self._steps.pop(0) if self._steps else ModelResponse(text="done")


class Console:
    """Tiny output helper: ANSI styling only when it will render."""

    def __init__(self, color: bool) -> None:
        self.color = color

    def _style(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def title(self, text: str) -> None:
        print(self._style("1", text))

    def scene(self, number: int, title: str) -> None:
        print()
        print(self._style("1;36", f"{number}. {title}"))

    def ok(self, text: str) -> None:
        print(f"  {self._style('32', '✔')} {text}")

    def blocked(self, text: str) -> None:
        print(f"  {self._style('31', '✘')} {text}")

    def detail(self, text: str) -> None:
        print(self._style("2", f"    {text}"))


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise DemoFailure(message)


def _compact(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"))


def _short_digest(digest: str) -> str:
    return f"{digest[:16]}…"


def _with_model(agent: Orchestrator, steps: list[ModelResponse]) -> ScriptedModel:
    model = ScriptedModel(steps)
    llm: LLMClient = model
    agent.llm = llm
    return model


def _work_order_call(equipment_id: str, priority: str) -> ModelResponse:
    return ModelResponse(
        tool_name="work_order_create",
        tool_args={
            "equipment_id": equipment_id,
            "summary": "Inspect radiator after coolant alert",
            "priority": priority,
        },
    )


async def _reject_reason(agent: Orchestrator, pending: dict[str, Any], token: str) -> str:
    try:
        await agent.execute_approved(SESSION, pending, token)
    except ApprovalRequired as e:
        return e.reason
    raise DemoFailure("a rejected action was executed")


async def _scene_read(con: Console, agent: Orchestrator) -> None:
    con.scene(1, "READ tool runs directly")
    call = ModelResponse(
        tool_name="equipment_lookup",
        tool_args={"equipment_id": "TRX-1042", "metrics": ["engine_hours"]},
    )
    answer = "TRX-1042 has 1812 engine hours (source: equipment_lookup)."
    model = _with_model(agent, [call, ModelResponse(text=answer)])
    question = "How many engine hours does TRX-1042 have?"
    con.detail(f'user: "{question}"')
    result = await agent.run(SESSION, question)
    _expect(result.pending_approval is None, "a READ tool stopped at the gate")
    _expect(len(model.tool_results) == 1, "the READ tool did not run")
    con.ok(f"tool call: equipment_lookup {_compact(call.tool_args)}")
    con.detail(f"tool result: {_compact(model.tool_results[0])}")
    con.ok(f"answer: {result.answer}")


async def _scene_invalid(con: Console, agent: Orchestrator) -> None:
    con.scene(2, "Invalid arguments never execute")
    bad = {"equipment_id": "TRX-1042", "urgent": True}
    good = {"equipment_id": "TRX-1042", "metrics": ["alerts"]}
    model = _with_model(
        agent,
        [
            ModelResponse(tool_name="equipment_lookup", tool_args=bad),
            ModelResponse(tool_name="equipment_lookup", tool_args=good),
            ModelResponse(text="TRX-1042 has an active alert: coolant_temp_high."),
        ],
    )
    result = await agent.run(SESSION, "Any alerts on TRX-1042?")
    _expect(len(model.tool_results) == 2, "expected one rejection and one execution")
    feedback = str(model.tool_results[0].get("error", ""))
    problems = re.findall(r"'type': '(\w+)', 'loc': \('(\w+)',\)", feedback)
    _expect(problems == [("extra_forbidden", "urgent")], "validation errors were not fed back")
    _expect("found" in model.tool_results[1], "the corrected call did not run")
    con.blocked(f"model sent {_compact(bad)}")
    for kind, loc in problems:
        con.detail(f"fed back to the model: {kind} on '{loc}'")
    con.ok(f"model corrected the call: {_compact(good)}")
    con.ok(f"answer: {result.answer}")


async def _scene_gate(con: Console, agent: Orchestrator) -> dict[str, Any]:
    con.scene(3, "WRITE stops at the approval gate")
    _with_model(agent, [_work_order_call("TRX-1042", "high")])
    request = "Open a high-priority work order for TRX-1042."
    con.detail(f'user: "{request}"')
    result = await agent.run(SESSION, request)
    pending = result.pending_approval
    if pending is None:
        raise DemoFailure("a WRITE tool did not stop at the gate")
    con.blocked("not executed: pending_approval returned to the host application")
    con.detail(f"tool:   {pending['tool']}")
    con.detail("args:")
    for line in json.dumps(pending["args"], indent=2).splitlines():
        con.detail(f"  {line}")
    con.detail(f"digest: {_short_digest(pending['digest'])}")
    return pending


async def _scene_tamper(con: Console, agent: Orchestrator, pending: dict[str, Any]) -> None:
    con.scene(4, "Tampering is rejected")
    tampered = {**pending, "args": {**pending["args"], "priority": "low"}}
    con.detail("pending args altered after review: priority high -> low")
    reason = await _reject_reason(agent, tampered, "any-token")
    _expect(reason == "pending_action_tampered", f"unexpected reason: {reason}")
    con.blocked(f"rejected: {reason}; nothing executed")


async def _scene_mismatch(
    con: Console, agent: Orchestrator, guardrails: Guardrails, pending: dict[str, Any]
) -> None:
    con.scene(5, "A token for one action cannot run another")
    other_args = agent.registry.validate(
        "work_order_create",
        {
            "equipment_id": "TRX-2210",
            "summary": "Inspect radiator after coolant alert",
            "priority": "high",
        },
    )
    other = PendingAction.of("work_order_create", other_args)
    other_token = guardrails.approve(other, approver_id=APPROVER)
    con.detail(f"approved a different action: TRX-2210 ({_short_digest(other.digest)})")
    reason = await _reject_reason(agent, pending, other_token)
    _expect(reason == "approval_does_not_match_action", f"unexpected reason: {reason}")
    con.blocked(f"TRX-2210 token used on TRX-1042: {reason}")


async def _scene_approve(
    con: Console, agent: Orchestrator, guardrails: Guardrails, pending: dict[str, Any]
) -> tuple[str, str]:
    con.scene(6, "A human approves; the exact action runs")
    token = guardrails.approve(PendingAction(**pending), approver_id=APPROVER)
    con.detail(f"approver: {APPROVER}")
    con.detail(f"token issued: one-shot, expires in {TTL_SECONDS}s")
    result = await agent.execute_approved(SESSION, pending, token)
    _expect(result.get("created") is True, "the approved action did not create an order")
    con.ok(f"work order created: {result['order_id']} (no model call)")
    return token, str(result["order_id"])


async def _scene_replay(
    con: Console,
    agent: Orchestrator,
    guardrails: Guardrails,
    pending: dict[str, Any],
    token: str,
    order_id: str,
) -> None:
    con.scene(7, "Replay is refused; re-approval is idempotent")
    reason = await _reject_reason(agent, pending, token)
    _expect(reason == "approval_required", f"unexpected reason: {reason}")
    con.blocked(f"same token again: {reason} (already consumed)")
    fresh = guardrails.approve(PendingAction(**pending), approver_id=APPROVER)
    result = await agent.execute_approved(SESSION, pending, fresh)
    _expect(result.get("duplicate") is True, "re-approval was not flagged as a duplicate")
    _expect(result.get("order_id") == order_id, "re-approval created a different order")
    con.ok(f"approved again: duplicate, same order {result['order_id']}")


def _scene_audit(con: Console, audit: AuditLog) -> None:
    con.scene(8, "Audit trail")
    rows: list[tuple[str, str, str]] = []
    for r in audit.records:
        event = str(r["event"])
        if event == "model.call":
            continue
        if event == "tool.rejected":
            detail = f"reason={str(r['reason']).split(':')[0]}"
        elif event == "tool.executed":
            detail = f"ok={r['ok']}"
        elif event == "approval.used":
            detail = f"approver={r['approver']}"
        else:
            detail = "-"
        rows.append((event, str(r["tool"]), detail))
    writes = [e for e, t, _ in rows if e == "tool.executed" and t == "work_order_create"]
    _expect(len(writes) == 2, "the WRITE tool must execute only after approval")
    con.detail(f"{'event':<15} {'tool':<18} detail")
    for event, tool, detail in rows:
        con.detail(f"{event:<15} {tool:<18} {detail}")


async def _walkthrough(con: Console, pace: float) -> None:
    registry = register_example_tools(ToolRegistry())
    guardrails = Guardrails(registry, SessionPolicy("demo-user", "tenant-demo"))
    audit = AuditLog()
    # The scripted model is swapped per scene, so start with an empty plan.
    agent = Orchestrator(
        llm=ScriptedModel([]), registry=registry, guardrails=guardrails, audit=audit
    )

    async def beat() -> None:
        await asyncio.sleep(pace)

    await _scene_read(con, agent)
    await beat()
    await _scene_invalid(con, agent)
    await beat()
    pending = await _scene_gate(con, agent)
    await beat()
    await _scene_tamper(con, agent, pending)
    await beat()
    await _scene_mismatch(con, agent, guardrails, pending)
    await beat()
    token, order_id = await _scene_approve(con, agent, guardrails, pending)
    await beat()
    await _scene_replay(con, agent, guardrails, pending, token, order_id)
    await beat()
    _scene_audit(con, audit)


def _use_color() -> bool:
    return "NO_COLOR" not in os.environ and sys.stdout.isatty()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Approval-flow walkthrough (no credentials).")
    parser.add_argument("--pace", type=float, default=0.0, help="seconds to pause between scenes")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    con = Console(_use_color())
    con.title("Approval flow: a model proposes, a human decides")
    try:
        asyncio.run(_walkthrough(con, args.pace))
    except DemoFailure as e:
        print(f"\nUNEXPECTED OUTCOME: {e}", file=sys.stderr)
        return 1
    print()
    con.title("Summary: reads run, writes wait for a human, and nothing replays or drifts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
