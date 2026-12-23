"""Tool schemas and validation.

Every tool exposed to the model is declared here as a strict Pydantic model.
The model can only produce arguments that validate against these schemas;
anything else is rejected before execution and sent back for correction.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class ToolAccess(str, Enum):
    """Execution policy for a tool.

    READ tools may execute directly. WRITE tools always require an explicit
    human approval bound to the exact action before execution (see
    Guardrails.approve / Orchestrator.execute_approved).
    """

    READ = "read"
    WRITE = "write"


Metric = Literal["engine_hours", "fuel_level", "location", "alerts"]


class StrictArgs(BaseModel):
    """Base class for tool arguments: unknown fields are an error."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RemoteArgs(StrictArgs):
    """Arguments of a remote tool, already checked against its JSON Schema.

    The registry validates remote calls with the server's own schema, so this
    model must not reject fields it knows nothing about: it keeps them verbatim.
    `model_dump(mode="json")` therefore returns exactly the validated input,
    which keeps approval digests identical to local tools.
    """

    model_config = ConfigDict(extra="allow", str_strip_whitespace=False)


class DateRange(StrictArgs):
    start: date
    end: date

    @field_validator("end")
    @classmethod
    def end_after_start(cls, v: date, info: ValidationInfo) -> date:
        start = info.data.get("start")
        if start and v < start:
            raise ValueError("end must be on or after start")
        return v


def _default_metrics() -> list[Metric]:
    return ["engine_hours", "alerts"]


class EquipmentLookupArgs(StrictArgs):
    """Look up operational telemetry for a single machine.

    Use when the user asks about the status, usage or location history of a
    specific piece of equipment. Requires the equipment id; never guess it.
    """

    equipment_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$")
    date_range: DateRange | None = None
    metrics: list[Metric] = Field(
        default_factory=_default_metrics,
        max_length=4,
    )


class KnowledgeSearchArgs(StrictArgs):
    """Semantic + keyword search over the grounded document index.

    Use for questions answerable from documentation. Returns chunks with
    source references; answers must cite them.
    """

    query: str = Field(min_length=3, max_length=512)
    top_k: int = Field(default=5, ge=1, le=12)
    filters: dict[str, str] = Field(default_factory=dict)

    @field_validator("filters")
    @classmethod
    def bounded_filters(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 5:
            raise ValueError("at most 5 metadata filters")
        return v


class WorkOrderCreateArgs(StrictArgs):
    """Create a maintenance work order. WRITE tool: requires human approval."""

    equipment_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$")
    summary: str = Field(min_length=10, max_length=280)
    priority: Literal["low", "normal", "high"] = "normal"
    # Idempotency: retries of the same logical request must not duplicate
    # the side effect. When absent, the orchestrator derives the key from the
    # approved action's digest.
    idempotency_key: str | None = Field(default=None, max_length=64)
