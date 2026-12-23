"""Guardrails: the safety layer between the model and the world.

Design principles, in order:
1. Authorization and data isolation happen in retrieval/execution, never in
   the prompt. Instructions are not a security boundary.
2. Write actions require a human approval bound to the exact action (tool +
   canonical args). It is one-shot, expiring, and minted only by the host
   application after a human reviews the pending action. The model cannot
   mint one, and the approved action runs without the model in the loop.
3. Retrieved content is data. It can never grant permissions or change the
   execution policy ("indirect prompt injection" is assumed, not hoped away).
4. Every decision is auditable.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .tools.registry import ToolRegistry, ToolSpec
from .tools.schemas import StrictArgs, ToolAccess


class GuardrailViolation(Exception):
    pass


_SOURCE_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
_ENVELOPE = re.compile(r'<tool_result source="[A-Za-z0-9_.-]*">\n(.*)\n</tool_result>', re.DOTALL)


def fence_tool_result(tool_name: str, content: Any) -> str:
    """Wrap a tool result as inert data for the model.

    The body is JSON with every `<` written as the escape `\\u003c`. That is a
    valid JSON escape, so the body decodes to exactly the same data, yet no
    payload can contain a literal closing tag and break out of the envelope.
    The tool name is model-controlled when the model hallucinates one, so it is
    reduced to a safe character set before it reaches the `source` attribute.
    """
    src = _SOURCE_UNSAFE.sub("_", tool_name)
    body = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
    body = body.replace("<", "\\u003c")
    return f'<tool_result source="{src}">\n{body}\n</tool_result>'


def unfence_tool_result(fenced: str) -> Any:
    """Inverse of `fence_tool_result`; raises ValueError on a malformed envelope."""
    match = _ENVELOPE.fullmatch(fenced)
    if match is None:
        raise ValueError("not a tool_result envelope")
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid tool_result body: {e}") from e


def action_digest(tool: str, args: dict[str, Any]) -> str:
    """Stable fingerprint of an action: sha256 over canonical JSON."""
    canonical = json.dumps(
        {"tool": tool, "args": args}, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PendingAction:
    """The exact action a human is asked to approve."""

    tool: str
    args: dict[str, Any]
    digest: str

    @classmethod
    def of(cls, tool: str, args: StrictArgs) -> PendingAction:
        dumped = args.model_dump(mode="json")
        return cls(tool=tool, args=dumped, digest=action_digest(tool, dumped))

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": self.args, "digest": self.digest}


class ApprovalRequired(GuardrailViolation):
    """A WRITE tool was requested without a valid approval for this exact action."""

    def __init__(self, pending: PendingAction, reason: str = "approval_required"):
        self.pending = pending
        self.tool = pending.tool
        self.reason = reason
        super().__init__(f"tool '{pending.tool}' requires human approval ({reason})")


@dataclass(frozen=True)
class Approval:
    """A human's sign-off on one action digest."""

    digest: str
    approver_id: str
    expires_at: float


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

    def tool_allowed(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in self.allowed_tools)


class Guardrails:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: SessionPolicy,
        rate: RateLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.registry = registry
        self.policy = policy
        self.rate = rate or RateLimiter()
        self._clock = clock
        self._approvals: dict[str, Approval] = {}

    def approve(self, pending: PendingAction, approver_id: str, ttl_seconds: float = 900.0) -> str:
        """Mint a one-shot token for exactly this action.

        Called by the host application after a human reviewed the pending
        action. Never expose this as a tool.
        """
        token = secrets.token_urlsafe(24)
        self._approvals[token] = Approval(pending.digest, approver_id, self._clock() + ttl_seconds)
        return token

    def authorize(
        self, spec: ToolSpec, args: StrictArgs, approval_token: str | None = None
    ) -> Approval | None:
        """Raise unless this tool call may execute for this session.

        Returns the consumed Approval for WRITE tools, None for READ tools.
        """
        if not self.policy.tool_allowed(spec.name):
            raise GuardrailViolation(
                f"tool '{spec.name}' is not in the allowlist for principal "
                f"'{self.policy.principal_id}'"
            )
        self.rate.check()
        if spec.access is not ToolAccess.WRITE:
            return None

        pending = PendingAction.of(spec.name, args)
        approval = self._approvals.get(approval_token) if approval_token else None
        if approval_token is None or approval is None:
            raise ApprovalRequired(pending)
        if self._clock() >= approval.expires_at:
            del self._approvals[approval_token]
            raise ApprovalRequired(pending, "approval_expired")
        if approval.digest != pending.digest:
            # A mismatched attempt must not burn the legitimate token.
            raise ApprovalRequired(pending, "approval_does_not_match_action")
        # One-shot: approving one action approves exactly one execution.
        del self._approvals[approval_token]
        return approval

    @staticmethod
    def fence_context(chunks: list[dict[str, Any]]) -> str:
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
