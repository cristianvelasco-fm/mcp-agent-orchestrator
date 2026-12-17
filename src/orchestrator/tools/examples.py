"""Example tool wiring with synthetic in-memory backends.

These executors stand in for the real integrations (machinery telemetry API,
vector index, work-order system) so the repository runs end to end with no
credentials and no real data.
"""

from __future__ import annotations

from typing import Any

from .registry import ToolRegistry
from .schemas import (
    EquipmentLookupArgs,
    KnowledgeSearchArgs,
    ToolAccess,
    WorkOrderCreateArgs,
)

_TELEMETRY = {
    "TRX-1042": {"engine_hours": 1812, "fuel_level": 0.62, "alerts": ["coolant_temp_high"]},
    "TRX-2210": {"engine_hours": 455, "fuel_level": 0.91, "alerts": []},
}

_DOCS = [
    {
        "id": "maint-014",
        "source": "maintenance-manual:coolant",
        "text": (
            "Coolant temperature alerts above threshold require stopping the engine "
            "and inspecting the radiator before the next shift."
        ),
    },
    {
        "id": "ops-007",
        "source": "operations-guide:fuel",
        "text": (
            "Refuel planning should start when fuel level drops under 25 percent for field units."
        ),
    },
]

_WORK_ORDERS: dict[str, dict[str, Any]] = {}


def register_example_tools(registry: ToolRegistry) -> ToolRegistry:
    @registry.register(
        "equipment_lookup",
        EquipmentLookupArgs.__doc__ or "",
        EquipmentLookupArgs,
        ToolAccess.READ,
    )
    async def equipment_lookup(args: EquipmentLookupArgs) -> dict[str, Any]:
        record = _TELEMETRY.get(args.equipment_id)
        if record is None:
            return {"found": False, "equipment_id": args.equipment_id}
        return {
            "found": True,
            "equipment_id": args.equipment_id,
            "metrics": {m: record.get(m) for m in args.metrics if m in record},
        }

    @registry.register(
        "knowledge_search",
        KnowledgeSearchArgs.__doc__ or "",
        KnowledgeSearchArgs,
        ToolAccess.READ,
    )
    async def knowledge_search(args: KnowledgeSearchArgs) -> dict[str, Any]:
        terms = args.query.lower().split()
        scored = [(sum(t in d["text"].lower() for t in terms), d) for d in _DOCS]
        hits = [d for s, d in sorted(scored, key=lambda x: -x[0]) if s > 0]
        return {"chunks": hits[: args.top_k]}

    @registry.register(
        "work_order_create",
        WorkOrderCreateArgs.__doc__ or "",
        WorkOrderCreateArgs,
        ToolAccess.WRITE,
    )
    async def work_order_create(args: WorkOrderCreateArgs) -> dict[str, Any]:
        key = args.idempotency_key or f"{args.equipment_id}:{args.summary[:40]}"
        if key in _WORK_ORDERS:  # retry-safe: same key, same order, no duplicate
            return {"created": False, "duplicate": True, **_WORK_ORDERS[key]}
        order = {
            "order_id": f"WO-{len(_WORK_ORDERS) + 1:04d}",
            "equipment_id": args.equipment_id,
            "priority": args.priority,
        }
        _WORK_ORDERS[key] = order
        return {"created": True, **order}

    return registry
