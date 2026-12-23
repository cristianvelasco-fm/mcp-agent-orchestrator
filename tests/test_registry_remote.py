"""Registry support for remote tools: JSON Schema validation and retry safety."""

from __future__ import annotations

from typing import Any

import pytest

from orchestrator import ToolRegistry
from orchestrator.tools.registry import InvalidToolArgs, ToolSpec
from orchestrator.tools.schemas import RemoteArgs, StrictArgs, ToolAccess

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "equipment_id": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["equipment_id"],
}


async def _noop(args: Any) -> dict[str, Any]:
    return {}


def remote_spec(
    name: str = "demo__x",
    schema: dict[str, Any] | None = None,
    access: ToolAccess = ToolAccess.WRITE,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="remote tool",
        args_model=RemoteArgs,
        access=access,
        executor=_noop,
        input_schema=SCHEMA if schema is None else schema,
    )


def registry_with(spec: ToolSpec) -> ToolRegistry:
    registry = ToolRegistry()
    registry.add(spec)
    return registry


def test_remote_valid_args_roundtrip() -> None:
    registry = registry_with(remote_spec())
    raw = {"equipment_id": "TRX-1042", "note": "check coolant"}
    args = registry.validate("demo__x", raw)
    assert isinstance(args, RemoteArgs)
    assert args.model_dump(mode="json") == raw


def test_remote_extra_property_rejected() -> None:
    registry = registry_with(remote_spec())
    with pytest.raises(InvalidToolArgs) as exc:
        registry.validate("demo__x", {"equipment_id": "TRX-1042", "force": True})
    assert exc.value.errors
    assert {"loc", "msg"} <= set(exc.value.errors[0])


def test_remote_explicit_additional_properties_true_allowed() -> None:
    schema = {**SCHEMA, "additionalProperties": True}
    registry = registry_with(remote_spec(schema=schema))
    raw = {"equipment_id": "TRX-1042", "force": True}
    assert registry.validate("demo__x", raw).model_dump(mode="json") == raw


def test_remote_type_error_rejected() -> None:
    registry = registry_with(remote_spec())
    with pytest.raises(InvalidToolArgs) as exc:
        registry.validate("demo__x", {"equipment_id": 5})
    assert exc.value.errors[0]["loc"] == ["equipment_id"]


def test_remote_missing_required_rejected() -> None:
    registry = registry_with(remote_spec())
    with pytest.raises(InvalidToolArgs):
        registry.validate("demo__x", {})


def test_add_duplicate_rejected() -> None:
    registry = registry_with(remote_spec())
    with pytest.raises(ValueError, match="duplicate tool name"):
        registry.add(remote_spec())


def test_definitions_expose_input_schema() -> None:
    registry = registry_with(remote_spec())
    (definition,) = registry.definitions()
    assert definition["name"] == "demo__x"
    assert definition["parameters"] == SCHEMA


def test_retry_safe_matrix() -> None:
    class WithKey(StrictArgs):
        idempotency_key: str | None = None

    class WithoutKey(StrictArgs):
        value: int = 0

    def local(model: type[StrictArgs], access: ToolAccess) -> ToolSpec:
        return ToolSpec("local", "d", model, access, _noop)

    keyed: dict[str, Any] = {
        "type": "object",
        "properties": {"idempotency_key": {"type": "string"}},
    }
    assert local(WithoutKey, ToolAccess.READ).retry_safe
    assert local(WithKey, ToolAccess.WRITE).retry_safe
    assert not local(WithoutKey, ToolAccess.WRITE).retry_safe
    assert remote_spec(schema=keyed).retry_safe
    assert not remote_spec().retry_safe
    assert remote_spec(access=ToolAccess.READ).retry_safe
