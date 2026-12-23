"""Structured audit log: every tool decision is recorded.

Who asked, what the model wanted to do, what was validated, what executed,
what it cost. In production this sinks to the observability stack; here it
writes JSON lines so behavior is testable and greppable.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, TextIO


@dataclass
class AuditLog:
    sink: TextIO | None = None
    records: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, event: str, **data: Any) -> dict[str, Any]:
        record = {
            "id": uuid.uuid4().hex,
            "ts": time.time(),
            "event": event,
            **data,
        }
        self.records.append(record)
        if self.sink:
            self.sink.write(json.dumps(record, default=str) + "\n")
            self.sink.flush()
        return record

    # Convenience wrappers keep call sites honest about what they log.
    def tool_requested(self, session: str, tool: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        return self.emit("tool.requested", session=session, tool=tool, raw_args=raw_args)

    def tool_rejected(self, session: str, tool: str, reason: str) -> dict[str, Any]:
        return self.emit("tool.rejected", session=session, tool=tool, reason=reason)

    def tool_executed(self, session: str, tool: str, ms: float, ok: bool) -> dict[str, Any]:
        return self.emit("tool.executed", session=session, tool=tool, duration_ms=ms, ok=ok)

    def tool_outcome_unknown(self, session: str, tool: str, reason: str) -> dict[str, Any]:
        """A non-idempotent write failed in a way that does not prove it did not happen."""
        return self.emit("tool.outcome_unknown", session=session, tool=tool, reason=reason)

    def approval_used(self, session: str, tool: str, digest: str, approver: str) -> dict[str, Any]:
        return self.emit(
            "approval.used", session=session, tool=tool, digest=digest, approver=approver
        )

    def tool_imported(self, name: str, access: str, hints: dict[str, Any]) -> dict[str, Any]:
        """A remote tool entered the registry; `hints` are the server's claims, not policy."""
        return self.emit("tool.imported", tool=name, access=access, hints=hints)

    def model_call(
        self, session: str, model: str, in_tokens: int, out_tokens: int, ms: float
    ) -> dict[str, Any]:
        return self.emit(
            "model.call",
            session=session,
            model=model,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            duration_ms=ms,
        )
