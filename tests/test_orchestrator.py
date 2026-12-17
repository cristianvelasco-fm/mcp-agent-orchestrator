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
from orchestrator.tools.schemas import StrictArgs, ToolAccess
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


@pytest.mark.asyncio
async def test_unknown_tool_does_not_crash_the_loop():
    llm = ScriptedLLM([
        ModelResponse(tool_name="does_not_exist", tool_args={}),
        ModelResponse(text="recovered"),
    ])
    agent = make_agent(llm)
    result = await agent.run("s5", "call something odd")
    assert result.answer == "recovered"
    rejected = [r for r in agent.audit.records if r["event"] == "tool.rejected"]
    assert rejected and rejected[0]["reason"] == "unknown_tool"
    error = llm.last_tool_result["error"]
    assert "does not exist" in error and "equipment_lookup" in error


@pytest.mark.asyncio
async def test_non_retryable_executor_failure_is_not_retried():
    class PingArgs(StrictArgs):
        pass

    calls = {"n": 0}
    registry = ToolRegistry()

    @registry.register("ping", "Always fails.", PingArgs, ToolAccess.READ)
    async def ping(args):
        calls["n"] += 1
        raise ValueError("bad payload")

    llm = ScriptedLLM([
        ModelResponse(tool_name="ping", tool_args={}),
        ModelResponse(text="could not verify"),
    ])
    agent = Orchestrator(
        llm=llm, registry=registry,
        guardrails=Guardrails(registry, SessionPolicy("tester", "tenant-1")), audit=AuditLog(),
    )
    result = await agent.run("s6", "ping it")
    assert result.answer == "could not verify"
    assert calls["n"] == 1
    assert agent.breakers["ping"]._failures == 1
    assert "ValueError" in llm.last_tool_result["error"]


@pytest.mark.asyncio
async def test_assistant_tool_call_precedes_tool_message_with_same_id():
    llm = ScriptedLLM([
        ModelResponse(tool_name="equipment_lookup", tool_args={"equipment_id": "TRX-1042"}),
        ModelResponse(text="1812 hours"),
    ])
    await make_agent(llm).run("s7", "hours?")
    second_call = llm.seen_messages[1]
    i = next(k for k, m in enumerate(second_call) if m["role"] == "assistant")
    call_id = second_call[i]["tool_calls"][0]["id"]
    assert call_id
    assert second_call[i + 1]["role"] == "tool"
    assert second_call[i + 1]["tool_call_id"] == call_id


@pytest.mark.asyncio
async def test_provider_tool_call_id_is_preserved():
    llm = ScriptedLLM([
        ModelResponse(tool_name="equipment_lookup", tool_args={"equipment_id": "TRX-1042"}, tool_call_id="call_abc"),
        ModelResponse(text="ok"),
    ])
    await make_agent(llm).run("s8", "hours?")
    msgs = llm.seen_messages[1]
    assert any(m.get("tool_calls", [{}])[0].get("id") == "call_abc" for m in msgs if m["role"] == "assistant")
    assert any(m.get("tool_call_id") == "call_abc" for m in msgs if m["role"] == "tool")


@pytest.mark.asyncio
async def test_non_retryable_error_raises_immediately_and_counts_failure():
    calls = {"n": 0}

    async def broken():
        calls["n"] += 1
        raise ValueError("nope")

    breaker = CircuitBreaker("broken")
    with pytest.raises(ValueError):
        await call_with_resilience(broken, breaker, timeout_s=1, max_retries=2)
    assert calls["n"] == 1
    assert breaker._failures == 1
