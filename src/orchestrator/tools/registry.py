"""Tool registry: the only place where tools become callable.

A tool is registered with its argument schema, access policy and executor.
The registry produces the JSON Schema definitions sent to the model and
validates every call before anything executes.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .schemas import RemoteArgs, StrictArgs, ToolAccess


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


# Executors take their own StrictArgs subclass; `Any` keeps registration ergonomic.
Executor = Callable[[Any], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[StrictArgs]
    access: ToolAccess
    executor: Executor
    # Remote (MCP) tools carry the server's JSON Schema instead of a Pydantic
    # model; `hints` keeps their annotations for the audit log, never for policy.
    input_schema: dict[str, Any] | None = None
    hints: dict[str, Any] = field(default_factory=dict)

    @property
    def accepts_idempotency_key(self) -> bool:
        if self.input_schema is not None:
            return "idempotency_key" in self.input_schema.get("properties", {})
        return "idempotency_key" in self.args_model.model_fields

    @property
    def retry_safe(self) -> bool:
        """Whether a failed call may be repeated without risking a duplicate.

        A timeout does not prove a write did not happen, so only reads and
        writes that take an idempotency key are safe to retry.
        """
        return self.access is ToolAccess.READ or self.accepts_idempotency_key

    def json_schema(self) -> dict[str, Any]:
        """OpenAI/MCP-compatible function definition."""
        parameters = (
            self.input_schema
            if self.input_schema is not None
            else self.args_model.model_json_schema()
        )
        return {"name": self.name, "description": self.description, "parameters": parameters}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[StrictArgs],
        access: ToolAccess,
    ) -> Callable[[Executor], Executor]:
        def decorator(fn: Executor) -> Executor:
            if not inspect.iscoroutinefunction(fn):
                raise TypeError(f"executor for '{name}' must be async")
            self.add(ToolSpec(name, description, args_model, access, fn))
            return fn

        return decorator

    def add(self, spec: ToolSpec) -> None:
        """Register a prebuilt spec (used for tools imported from MCP servers)."""
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound(name) from None

    def definitions(self) -> list[dict[str, Any]]:
        return [t.json_schema() for t in self._tools.values()]

    def validate(self, name: str, raw_args: dict[str, Any]) -> StrictArgs:
        spec = self.get(name)
        if spec.input_schema is not None:
            return self._validate_remote(spec, raw_args)
        try:
            return spec.args_model.model_validate(raw_args)
        except ValidationError as e:
            raise InvalidToolArgs(name, e.errors(include_url=False)) from None

    @staticmethod
    def _validate_remote(spec: ToolSpec, raw_args: dict[str, Any]) -> StrictArgs:
        # Imported here so the core package works without the optional extra.
        from jsonschema import Draft202012Validator

        assert spec.input_schema is not None
        # JSON Schema allows extra properties by default; for a model-driven call
        # that would let unreviewed arguments reach a remote server, so a schema
        # that does not say otherwise is treated as closed.
        schema = {"additionalProperties": False, **spec.input_schema}
        found = sorted(
            Draft202012Validator(schema).iter_errors(raw_args),
            key=lambda e: [str(p) for p in e.absolute_path],
        )
        if found:
            errors = [{"loc": list(e.absolute_path), "msg": e.message} for e in found]
            raise InvalidToolArgs(spec.name, errors)
        return RemoteArgs.model_validate(raw_args)
