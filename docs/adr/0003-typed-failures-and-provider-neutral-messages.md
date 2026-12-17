# ADR-0003: Typed failures and provider-neutral messages

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

An early version of the loop crashed the turn when the model requested a tool
that does not exist or when an executor raised a non-retryable error. It also
used a message shape that only matched one provider's conventions, which would
make every adapter a special case.

## Decision

- **Failures are data, not exceptions, at the loop boundary.** Unknown tool
  names and non-retryable executor errors become structured tool errors that
  are fed back to the model. Only the exception type is surfaced, never its
  message, to avoid leaking internals (paths, hostnames, stack details).
- **Non-retryable errors count against the circuit breaker but are never
  retried.** Retrying cannot help, while repeated failures should still open
  the breaker.
- **Provider-neutral message protocol.** An assistant turn carries `tool_calls`,
  and every tool message is linked to its call by `tool_call_id`. Provider
  adapters translate this shape to and from their own API.
- **One tool call per model turn, for now.** The loop handles a single tool call
  per turn; this is a documented limitation.

## Alternatives considered

- **Let exceptions propagate.** Simple, but one bad model output would abort the
  whole run and leave no audit trail of the decision.
- **Surface the full exception message to the model.** Helpful for
  self-correction, but it can leak internal details into the model context and
  from there to users.

## Consequences

- A turn never crashes because of a bad tool name or a failing executor; the
  model sees a typed error and can recover or stop.
- Adapters carry the cost of translating the neutral format per provider.
- Parallel tool calls are not supported until the loop and the approval flow are
  extended to handle several calls per turn.
