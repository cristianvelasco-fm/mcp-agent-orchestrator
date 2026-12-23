"""The agent loop: plan -> validate -> execute -> observe, bounded.

This is deliberately a small, explicit state machine rather than a framework.
In production the properties that matter are controllability, debuggability
and testability: every transition is visible, every failure mode is typed,
and the whole loop is a few hundred lines you can read in one sitting.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from .audit import AuditLog
from .guardrails import (
    ApprovalRequired,
    Guardrails,
    GuardrailViolation,
    PendingAction,
    fence_tool_result,
)
from .llm import SYSTEM_PROMPT, LLMClient, ModelConfig, ModelResponse, Task
from .resilience import (
    MAX_RETRIES,
    CircuitBreaker,
    CircuitOpen,
    RetryableError,
    call_with_resilience,
)
from .tools.registry import InvalidToolArgs, ToolNotFound, ToolRegistry, ToolSpec

MAX_STEPS = 6  # hard ceiling on tool hops per user turn


@dataclass
class AgentResult:
    answer: str
    steps: int
    pending_approval: dict[str, Any] | None = None  # set when a WRITE tool awaits a human


@dataclass
class Orchestrator:
    llm: LLMClient
    registry: ToolRegistry
    guardrails: Guardrails
    audit: AuditLog
    config: ModelConfig = field(default_factory=ModelConfig)
    breakers: dict[str, CircuitBreaker] = field(default_factory=dict)

    def _breaker(self, tool: str) -> CircuitBreaker:
        if tool not in self.breakers:
            self.breakers[tool] = CircuitBreaker(name=tool)
        return self.breakers[tool]

    async def execute_approved(
        self, session_id: str, pending: dict[str, Any], approval_token: str
    ) -> dict[str, Any]:
        """Execute exactly the action a human approved, with no model call.

        The pending dict is re-validated and re-digested, so neither the tool
        nor its arguments can differ from what the human reviewed.
        """
        tool_name = pending["tool"]
        args = self.registry.validate(tool_name, pending["args"])
        spec = self.registry.get(tool_name)
        recomputed = PendingAction.of(tool_name, args)
        if recomputed.digest != pending["digest"]:
            self.audit.tool_rejected(session_id, tool_name, "pending_action_tampered")
            raise ApprovalRequired(recomputed, "pending_action_tampered")

        try:
            approval = self.guardrails.authorize(spec, args, approval_token)
        except ApprovalRequired as e:
            self.audit.tool_rejected(session_id, tool_name, e.reason)
            raise
        except GuardrailViolation as e:
            self.audit.tool_rejected(session_id, tool_name, str(e))
            raise

        # The orchestrator, not the model, supplies the idempotency key so
        # re-approving the same action cannot create a duplicate.
        if spec.accepts_idempotency_key and getattr(args, "idempotency_key", None) is None:
            args = args.model_copy(update={"idempotency_key": recomputed.digest[:32]})

        if approval is not None:
            self.audit.approval_used(session_id, tool_name, recomputed.digest, approval.approver_id)

        t0 = time.monotonic()
        try:
            result = await call_with_resilience(
                partial(spec.executor, args),
                self._breaker(tool_name),
                max_retries=_max_retries(spec),
            )
        except RetryableError as e:
            self.audit.tool_executed(
                session_id, tool_name, (time.monotonic() - t0) * 1000, ok=False
            )
            if spec.retry_safe:
                raise
            # A timeout does not prove the write did not happen, so it was not
            # retried; the host must check the remote state before trying again.
            self.audit.tool_outcome_unknown(session_id, tool_name, str(e))
            raise RetryableError(f"outcome unknown for '{tool_name}': {e}") from e
        except Exception:
            self.audit.tool_executed(
                session_id, tool_name, (time.monotonic() - t0) * 1000, ok=False
            )
            raise
        self.audit.tool_executed(session_id, tool_name, (time.monotonic() - t0) * 1000, ok=True)
        return result

    async def run(
        self,
        session_id: str,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        messages = list(history or [])
        messages.append({"role": "user", "content": user_message})
        model = self.config.for_task(Task.REASON)

        for step in range(1, MAX_STEPS + 1):
            t0 = time.monotonic()
            response: ModelResponse = await self.llm.complete(
                model=model,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=self.registry.definitions(),
                temperature=self.config.temperature,
            )
            self.audit.model_call(
                session_id,
                model,
                response.input_tokens,
                response.output_tokens,
                (time.monotonic() - t0) * 1000,
            )

            tool_name = response.tool_name
            if tool_name is None:
                return AgentResult(answer=response.text or "", steps=step)

            raw_args = response.tool_args or {}
            self.audit.tool_requested(session_id, tool_name, raw_args)

            # Provider-neutral protocol: the assistant turn that requested the
            # tool precedes every tool message, linked by call id.
            call_id = response.tool_call_id or f"call_{uuid.uuid4().hex[:12]}"
            messages.append(
                {
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [{"id": call_id, "name": tool_name, "arguments": raw_args}],
                }
            )

            # 1) Validate arguments. Invalid args never execute and never
            #    blind-retry: the model gets the errors and must correct.
            try:
                args = self.registry.validate(tool_name, raw_args)
            except ToolNotFound:
                self.audit.tool_rejected(session_id, tool_name, "unknown_tool")
                available = ", ".join(d["name"] for d in self.registry.definitions())
                messages.append(
                    _tool_error(
                        tool_name,
                        call_id,
                        f"Tool '{tool_name}' does not exist. Available tools: {available}.",
                    )
                )
                continue
            except InvalidToolArgs as e:
                self.audit.tool_rejected(session_id, tool_name, f"invalid_args: {e.errors}")
                messages.append(
                    _tool_error(
                        tool_name,
                        call_id,
                        f"Invalid arguments: {e.errors}. Correct them and try once more.",
                    )
                )
                continue

            spec = self.registry.get(tool_name)

            # 2) Authorize: allowlist, rate limit, read/write policy. WRITE
            #    tools always stop here; approvals never enter the model loop
            #    (see execute_approved).
            try:
                self.guardrails.authorize(spec, args)
            except ApprovalRequired as e:
                self.audit.tool_rejected(session_id, tool_name, e.reason)
                return AgentResult(
                    answer=(
                        "This action changes data and needs a human approval. "
                        "I prepared the request; please review and approve it."
                    ),
                    steps=step,
                    pending_approval=e.pending.to_dict(),
                )
            except GuardrailViolation as e:
                self.audit.tool_rejected(session_id, tool_name, str(e))
                messages.append(_tool_error(tool_name, call_id, f"Not allowed: {e}"))
                continue

            # 3) Execute under timeout + bounded retries + circuit breaker.
            t1 = time.monotonic()
            try:
                result = await call_with_resilience(
                    partial(spec.executor, args),
                    self._breaker(tool_name),
                    max_retries=_max_retries(spec),
                )
            except (RetryableError, CircuitOpen) as e:
                self.audit.tool_executed(
                    session_id, tool_name, (time.monotonic() - t1) * 1000, ok=False
                )
                messages.append(
                    _tool_error(
                        tool_name,
                        call_id,
                        f"The tool failed ({e}). Answer with what you already have, "
                        "state explicitly what could not be verified, and do not retry.",
                    )
                )
                continue
            except Exception as e:
                # Non-retryable executor failure: never re-run the same call.
                self.audit.tool_executed(
                    session_id, tool_name, (time.monotonic() - t1) * 1000, ok=False
                )
                messages.append(
                    _tool_error(
                        tool_name,
                        call_id,
                        f"The tool failed with a non-retryable error ({type(e).__name__}). "
                        "Do not call it again with the same arguments; answer with what you "
                        "have and state what could not be verified.",
                    )
                )
                continue

            self.audit.tool_executed(session_id, tool_name, (time.monotonic() - t1) * 1000, ok=True)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": fence_tool_result(tool_name, result),
                }
            )

        return AgentResult(
            answer=(
                "I could not complete this within the allowed number of steps. "
                "Here is what I gathered so far; a human should take a look."
            ),
            steps=MAX_STEPS,
        )


def _max_retries(spec: ToolSpec) -> int:
    """Retries are a property of the tool: only calls that cannot duplicate a write repeat."""
    return MAX_RETRIES if spec.retry_safe else 0


def _tool_error(tool: str, call_id: str, message: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": tool,
        "content": fence_tool_result(tool, {"error": message}),
    }
