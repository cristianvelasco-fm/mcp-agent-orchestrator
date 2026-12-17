# ADR-0002: Human approval bound to the exact action

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Originally `SessionPolicy.approval_tokens` was a set of generic tokens. That had
three problems:

1. Any valid token approved any WRITE tool with any arguments.
2. The token was passed to `run()`, which consulted the model again, so a human
   could approve one set of arguments while the model executed another.
3. Nothing recorded who approved, and tokens never expired.

For a project whose main argument is agent safety, this was the most visible
weakness.

## Decision

- **Action digest:** `sha256` over the canonical JSON of `{tool, args}` (sorted
  keys, no whitespace).
- **`run()` never executes writes.** It returns
  `pending_approval = {tool, args, digest}` and no longer accepts a token.
- **The host application mints the token** with
  `Guardrails.approve(pending, approver_id, ttl_seconds)` after human review.
  This method is never exposed as a tool. The token is bound to the digest, is
  one-shot, and expires (900 seconds by default).
- **`execute_approved(session, pending, token)` runs the action without the
  model.** It re-validates the arguments, recomputes the digest and rejects a
  tampered action, verifies that the token matches, is unexpired and unused,
  derives the idempotency key from the digest, records the approver in the
  audit log, and executes under the resilience layer.
- **Typed rejections:** every refusal is an `ApprovalRequired` with a reason
  (`approval_required`, `approval_expired`, `approval_does_not_match_action`,
  `pending_action_tampered`). A token presented for a different action is not
  burned, so a mismatched attempt cannot invalidate a legitimate approval.

## Alternatives considered

- **Stateless signed token (HMAC/JWT) carrying the digest.** Needs no server-side
  storage, but one-shot semantics still require stored state, and it adds key
  management. Kept as a possible evolution if the gate has to span several
  processes.
- **Keep the token in `run()` and compare the arguments the model regenerates.**
  Rejected: it leaves the model on the critical path of an action that was
  already approved.

## Consequences

- Breaking API change: `run()` no longer takes `approval_token` and
  `SessionPolicy.approval_tokens` is removed. Acceptable in the 0.x series.
- Approvals live in the memory of the `Guardrails` instance. Running several
  replicas requires a shared approval store, which is left as an integration
  point.
- The approver identity is part of the audit trail, and retries or repeated
  approvals of the same action cannot duplicate the side effect.
