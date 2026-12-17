"""Tool registry: the only place where tools become callable.

A tool is registered with its argument schema, access policy and executor.
The registry produces the JSON Schema definitions sent to the model and
validates every call before anything executes.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Type

from pydantic import ValidationError

from .schemas import StrictArgs, ToolAccess


class ToolNotFound(Exception):
    pass


class InvalidToolArgs(Exception):
    """Raised when model-produced arguments fail schema validation.

    The orchestrator converts this into a correction message for the model;
    the tool is never executed with invalid arguments.
    """

    def __init__(self, tool: str, errors: Any):
        self.tool = tool
        self.errors = errors
        super().__init__(f"invalid arguments for tool '{tool}': {errors}")


Executor = Callable[[StrictArgs], Awaitable[dict]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: Type[StrictArgs]
    access: ToolAccess
    executor: Executor

    def json_schema(self) -> dict:
        """OpenAI/MCP-compatible function definition."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: Type[StrictArgs],
        access: ToolAccess,
    ) -> Callable[[Executor], Executor]:
        def decorator(fn: Executor) -> Executor:
            if not inspect.iscoroutinefunction(fn):
                raise TypeError(f"executor for '{name}' must be async")
            if name in self._tools:
                raise ValueError(f"duplicate tool name: {name}")
            self._tools[name] = ToolSpec(name, description, args_model, access, fn)
            return fn

        return decorator

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound(name) from None

    def definitions(self) -> list[dict]:
        return [t.json_schema() for t in self._tools.values()]

    def validate(self, name: str, raw_args: dict) -> StrictArgs:
        spec = self.get(name)
        try:
            return spec.args_model.model_validate(raw_args)
        except ValidationError as e:
            raise InvalidToolArgs(name, e.errors(include_url=False)) from None
