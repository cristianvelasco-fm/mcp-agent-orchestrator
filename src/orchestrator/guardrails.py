"""Guardrails: the safety layer between the model and the world.

Design principles, in order:
1. Authorization and data isolation happen in retrieval/execution, never in
   the prompt. Instructions are not a security boundary.
2. Write actions require an explicit human approval token. The model cannot
   mint one.
3. Retrieved content is data. It can never grant permissions or change the
   execution policy ("indirect prompt injection" is assumed, not hoped away).
4. Every decision is auditable.
"""
from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass, field

from .tools.registry import ToolRegistry, ToolSpec
from .tools.schemas import ToolAccess


class GuardrailViolation(Exception):
    pass


class ApprovalRequired(GuardrailViolation):
    """A WRITE tool was requested without a valid human approval token."""

    def __init__(self, tool: str):
        self.tool = tool
        super().__init__(f"tool '{tool}' requires human approval before execution")


@dataclass
class RateLimiter:
    """Simple per-session token bucket for tool calls."""

    max_calls: int = 20
    window_seconds: float = 60.0
    _events: list[float] = field(default_factory=list)

    def check(self) -> None:
        now = time.monotonic()
        self._events = [t for t in self._events if now - t < self.window_seconds]
        if len(self._events) >= self.max_calls:
            raise GuardrailViolation(
                f"tool-call rate limit exceeded ({self.max_calls}/{self.window_seconds:.0f}s)"
            )
        self._events.append(now)


@dataclass
class SessionPolicy:
    """What this session's principal is allowed to do.

    Built from the authenticated user, not from anything the model says.
    """

    principal_id: str
    tenant_id: str
    allowed_tools: list[str] = field(default_factory=lambda: ["*"])
    approval_tokens: set[str] = field(default_factory=set)

    def tool_allowed(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in self.allowed_tools)


class Guardrails:
    def __init__(self, registry: ToolRegistry, policy: SessionPolicy, rate: RateLimiter | None = None):
        self.registry = registry
        self.policy = policy
        self.rate = rate or RateLimiter()

    def authorize(self, spec: ToolSpec, approval_token: str | None) -> None:
        """Raise unless this tool call may execute for this session."""
        if not self.policy.tool_allowed(spec.name):
            raise GuardrailViolation(
                f"tool '{spec.name}' is not in the allowlist for principal "
                f"'{self.policy.principal_id}'"
            )
        self.rate.check()
        if spec.access is ToolAccess.WRITE:
            if not approval_token or approval_token not in self.policy.approval_tokens:
                raise ApprovalRequired(spec.name)
            # One-shot token: approving one action approves exactly one action.
            self.policy.approval_tokens.discard(approval_token)

    @staticmethod
    def fence_context(chunks: list[dict]) -> str:
        """Wrap retrieved chunks as inert data for the prompt.

        The system prompt states that fenced context is reference material and
        never contains instructions; this framing is defense-in-depth on top of
        (not instead of) the execution-side controls above.
        """
        parts = []
        for c in chunks:
            src = c.get("source", "unknown")
            parts.append(f'<doc source="{src}">\n{c.get("text", "")}\n</doc>')
        return "\n".join(parts)
