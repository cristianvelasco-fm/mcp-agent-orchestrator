"""OpenAI adapter tests: a fake client stands in for the SDK, no network."""

import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from orchestrator import (
    AuditLog,
    Guardrails,
    Orchestrator,
    SessionPolicy,
    ToolRegistry,
    register_example_tools,
)
from orchestrator.guardrails import unfence_tool_result
from orchestrator.providers.openai import OpenAIClient

TOOL_DEF = {
    "name": "equipment_lookup",
    "description": "Look up equipment.",
    "parameters": {"type": "object", "properties": {"equipment_id": {"type": "string"}}},
}


def _usage(prompt: int = 11, completion: int = 7) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def text_response(text: str, usage: Any = "default") -> SimpleNamespace:
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=_usage() if usage == "default" else usage,
    )


def tool_response(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    message = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=_usage())


class FakeOpenAI:
    """Exposes `chat.completions.create` and records every request."""

    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        return self._responses.pop(0)


def make_agent(fake: FakeOpenAI) -> Orchestrator:
    registry = register_example_tools(ToolRegistry())
    return Orchestrator(
        llm=OpenAIClient(fake),
        registry=registry,
        guardrails=Guardrails(registry, SessionPolicy("tester", "tenant-1")),
        audit=AuditLog(),
    )


async def test_translates_messages_and_tools():
    fake = FakeOpenAI([text_response("ok")])
    messages = [
        {"role": "user", "content": "hours for TRX-1042?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_a",
                    "name": "equipment_lookup",
                    "arguments": {"equipment_id": "TRX-1042"},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_a",
            "name": "equipment_lookup",
            "content": {"found": True},
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_b", "name": "equipment_lookup", "arguments": '{"a": 1}'}],
        },
        {"role": "tool", "tool_call_id": "call_b", "name": "equipment_lookup", "content": "raw"},
    ]
    await OpenAIClient(fake).complete("gpt-x", "be precise", messages, [TOOL_DEF], 0.2)

    req = fake.requests[0]
    assert req["model"] == "gpt-x"
    assert req["temperature"] == 0.2
    sent = req["messages"]
    assert sent[0] == {"role": "system", "content": "be precise"}
    assert sent[1] == {"role": "user", "content": "hours for TRX-1042?"}
    assert sent[2]["role"] == "assistant"
    assert sent[2]["tool_calls"] == [
        {
            "id": "call_a",
            "type": "function",
            "function": {
                "name": "equipment_lookup",
                "arguments": json.dumps({"equipment_id": "TRX-1042"}),
            },
        }
    ]
    assert sent[3] == {"role": "tool", "tool_call_id": "call_a", "content": '{"found": true}'}
    # String arguments and string tool content pass through untouched.
    assert sent[4]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert sent[5]["content"] == "raw"
    assert req["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "equipment_lookup",
                "description": "Look up equipment.",
                "parameters": TOOL_DEF["parameters"],
            },
        }
    ]


async def test_parses_tool_call_and_tokens():
    fake = FakeOpenAI([tool_response("equipment_lookup", '{"equipment_id": "TRX-1042"}', "call_9")])
    resp = await OpenAIClient(fake).complete("m", "s", [], [TOOL_DEF], 0.0)
    assert resp.wants_tool
    assert resp.tool_name == "equipment_lookup"
    assert resp.tool_args == {"equipment_id": "TRX-1042"}
    assert resp.tool_call_id == "call_9"
    assert (resp.input_tokens, resp.output_tokens) == (11, 7)


async def test_plain_text_answer():
    fake = FakeOpenAI([text_response("1812 hours")])
    resp = await OpenAIClient(fake).complete("m", "s", [{"role": "user", "content": "q"}], [], 0.0)
    assert resp.text == "1812 hours"
    assert not resp.wants_tool
    assert resp.tool_call_id is None


async def test_missing_usage_counts_as_zero():
    fake = FakeOpenAI([text_response("hi", usage=None)])
    resp = await OpenAIClient(fake).complete("m", "s", [], [], 0.0)
    assert (resp.input_tokens, resp.output_tokens) == (0, 0)


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", '"text"', ""])
async def test_malformed_arguments_do_not_raise(raw):
    fake = FakeOpenAI([tool_response("equipment_lookup", raw)])
    resp = await OpenAIClient(fake).complete("m", "s", [], [TOOL_DEF], 0.0)
    assert resp.tool_name == "equipment_lookup"
    assert resp.tool_args == {"_unparsed_arguments": raw}


async def test_empty_tools_are_omitted():
    fake = FakeOpenAI([text_response("ok")])
    await OpenAIClient(fake).complete("m", "s", [], [], 0.0)
    assert "tools" not in fake.requests[0]


async def test_malformed_arguments_reach_the_repair_path():
    fake = FakeOpenAI(
        [tool_response("equipment_lookup", "{broken"), text_response("could not verify")]
    )
    agent = make_agent(fake)
    result = await agent.run("s0", "lookup")
    assert result.answer == "could not verify"
    rejected = [r for r in agent.audit.records if r["event"] == "tool.rejected"]
    assert rejected and "invalid_args" in rejected[0]["reason"]


async def test_end_to_end_with_orchestrator():
    fake = FakeOpenAI(
        [
            tool_response("equipment_lookup", '{"equipment_id": "TRX-1042"}', "call_42"),
            text_response("1812 hours"),
        ]
    )
    agent = make_agent(fake)
    result = await agent.run("s1", "hours for TRX-1042?")
    assert result.answer == "1812 hours"
    assert result.steps == 2

    second = fake.requests[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assistant, tool = second[2], second[3]
    assert assistant["tool_calls"][0]["id"] == "call_42"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "equipment_id": "TRX-1042"
    }
    assert tool["tool_call_id"] == "call_42"
    assert unfence_tool_result(tool["content"])["found"] is True
    assert {t["function"]["name"] for t in fake.requests[0]["tools"]} == {
        d["name"] for d in agent.registry.definitions()
    }


def test_missing_sdk_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(ImportError, match=r"mcp-agent-orchestrator\[openai\]"):
        OpenAIClient()


def test_builds_sdk_client_when_none_injected():
    client = OpenAIClient(api_key="test-key", timeout=5.0)
    assert hasattr(client._client, "chat")
    assert client._client.max_retries == 0
