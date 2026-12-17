import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fakes import ScriptedLLM
from orchestrator import (
    AuditLog, Guardrails, Orchestrator, SessionPolicy, ToolRegistry, register_example_tools,
)
from orchestrator.llm import ModelResponse
from orchestrator.resilience import CircuitBreaker, CircuitOpen, RetryableError, call_with_resilience


def make_agent(llm, tokens=None):
    registry = register_example_tools(ToolRegistry())
    policy = SessionPolicy("tester", "tenant-1", approval_tokens=set(tokens or []))
    return Orchestrator(
        llm=llm, registry=registry,
        guardrails=Guardrails(registry, policy), audit=AuditLog(),
    )


@pytest.mark.asyncio
async def test_read_tool_executes_and_answers():
    llm = ScriptedLLM([
        ModelResponse(tool_name="equipment_lookup", tool_args={"equipment_id": "TRX-1042"}),
        ModelResponse(text="1812 hours"),
    ])
    result = await make_agent(llm).run("s1", "hours for TRX-1042?")
    assert result.answer == "1812 hours"
    assert llm.last_tool_result["found"] is True


@pytest.mark.asyncio
async def test_invalid_args_never_execute_and_model_gets_errors():
    llm = ScriptedLLM([
        ModelResponse(tool_name="equipment_lookup", tool_args={"equipment_id": "x", "bogus": 1}),
        ModelResponse(text="corrected"),
    ])
    agent = make_agent(llm)
    result = await agent.run("s2", "lookup")
    assert result.answer == "corrected"
    rejected = [r for r in agent.audit.records if r["event"] == "tool.rejected"]
    assert rejected and "invalid_args" in rejected[0]["reason"]


@pytest.mark.asyncio
async def test_write_tool_stops_at_approval_gate():
    llm = ScriptedLLM([
        ModelResponse(tool_name="work_order_create",
                      tool_args={"equipment_id": "TRX-1042", "summary": "Inspect radiator now", "priority": "high"}),
    ])
    result = await make_agent(llm).run("s3", "open a work order")
    assert result.pending_approval is not None
    assert result.pending_approval["tool"] == "work_order_create"


@pytest.mark.asyncio
async def test_write_tool_executes_with_one_shot_token():
    llm = ScriptedLLM([
        ModelResponse(tool_name="work_order_create",
                      tool_args={"equipment_id": "TRX-2210", "summary": "Scheduled maintenance pass", "priority": "low"}),
        ModelResponse(text="created"),
    ])
    agent = make_agent(llm, tokens={"tok-1"})
    result = await agent.run("s4", "create order", approval_token="tok-1")
    assert result.answer == "created"
    assert llm.last_tool_result["created"] is True
    # token is one-shot
    assert "tok-1" not in agent.guardrails.policy.approval_tokens


@pytest.mark.asyncio
async def test_retries_are_bounded_then_circuit_opens():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        raise RetryableError("boom")

    breaker = CircuitBreaker("flaky", failure_threshold=3, cooldown_seconds=60)
    with pytest.raises(RetryableError):
        await call_with_resilience(flaky, breaker, timeout_s=1, max_retries=2)
    assert calls["n"] == 3  # 1 try + 2 retries, never more
    with pytest.raises(CircuitOpen):
        await call_with_resilience(flaky, breaker, timeout_s=1, max_retries=2)
