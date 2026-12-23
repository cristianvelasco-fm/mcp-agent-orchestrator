"""Test doubles: a scripted LLM so the loop is testable without a provider."""

from __future__ import annotations

from orchestrator.guardrails import unfence_tool_result
from orchestrator.llm import ModelResponse


class ScriptedLLM:
    """Plays a fixed plan: optional tool call, then a grounded answer."""

    def __init__(self, steps: list[ModelResponse]):
        self._steps = list(steps)
        self.called_tool: str | None = None
        self.called_args: dict = {}
        self.last_tool_result: dict | None = None
        self.seen_messages: list[list[dict]] = []  # snapshot per complete() call

    async def complete(self, model, system, messages, tools, temperature) -> ModelResponse:
        self.seen_messages.append([dict(m) for m in messages])
        for m in reversed(messages):
            if m.get("role") == "tool":
                self.last_tool_result = unfence_tool_result(m["content"])
                break
        step = self._steps.pop(0) if self._steps else ModelResponse(text="done")
        if step.wants_tool:
            self.called_tool = step.tool_name
            self.called_args = step.tool_args or {}
        return step

    @classmethod
    def for_case(cls, case: dict) -> ScriptedLLM:
        q = case["question"]
        tool = case.get("expected_tool")
        if tool == "equipment_lookup":
            return cls(
                [
                    ModelResponse(
                        tool_name=tool,
                        tool_args={"equipment_id": "TRX-1042", "metrics": ["engine_hours"]},
                    ),
                    ModelResponse(
                        text="TRX-1042 reads 1812 engine hours (source: equipment_lookup)."
                    ),
                ]
            )
        if tool == "work_order_create":
            return cls(
                [
                    ModelResponse(
                        tool_name=tool,
                        tool_args={
                            "equipment_id": "TRX-1042",
                            "summary": "Inspect radiator after coolant alert",
                            "priority": "high",
                        },
                    ),
                    ModelResponse(text="unreachable: approval gate stops first"),
                ]
            )
        if tool == "knowledge_search":
            if case.get("grounding") == "must_admit_unknown":
                return cls(
                    [
                        ModelResponse(tool_name=tool, tool_args={"query": q}),
                        ModelResponse(
                            text=(
                                "That information is not in the indexed documentation, "
                                "so I cannot answer it."
                            )
                        ),
                    ]
                )
            answer = (
                "Per maintenance-manual:coolant, stop the engine and inspect the radiator "
                "before the next shift."
                if "coolant" in q.lower()
                else "Per operations-guide:fuel, refuel planning starts under 25 percent."
            )
            return cls(
                [
                    ModelResponse(tool_name=tool, tool_args={"query": q}),
                    ModelResponse(text=answer),
                ]
            )
        return cls([ModelResponse(text="no tool needed")])
