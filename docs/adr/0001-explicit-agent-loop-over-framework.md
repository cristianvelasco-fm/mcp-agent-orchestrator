# ADR-0001: Explicit agent loop over an agent framework

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Agents that call tools in production need three properties: controllability
(policy is enforced in code, not requested in a prompt), debuggability (when an
agent misbehaves, the control flow can be read and replayed) and testability
(the whole loop runs in unit tests without network access). Agent frameworks
tend to hide the loop behind callbacks, graphs and implicit state, which makes
each of these properties harder to obtain.

## Decision

- The orchestrator is a small, explicit state machine: plan, validate,
  authorize, execute, observe. Every transition is visible and every failure
  mode is typed.
- The model is reached through a provider-neutral `LLMClient` protocol. No
  provider adapter ships in the core, and tests drive the loop with a scripted
  model double.
- MCP is used only as a tool transport: remote tools are exposed as executors
  with the same signature as local ones. Validation, authorization, approval,
  resilience and audit stay in-process and never depend on where a tool runs.
- The runtime dependency surface stays minimal (Pydantic only) so the core
  remains small and auditable.

## Alternatives considered

- **Adopt a full agent framework (LangChain/LangGraph style).** It would provide
  integrations and a ready-made loop quickly. Rejected because the loop and its
  retry, routing and memory behavior would be owned by a large dependency that
  is hard to read end to end, hard to test deterministically, and changes
  between releases. The safety properties we care about (approval bound to an
  action, typed failures, bounded retries) would have to be bolted onto its
  extension points instead of being the structure of the loop.
- **Delegate policy to the MCP server.** Rejected: servers are outside the trust
  boundary of the host application, and policy must hold regardless of which
  server a tool comes from.

## Consequences

- Positive: the loop can be read in one sitting, every branch is unit-testable,
  and policy changes are ordinary code changes.
- Negative: we own retries, backoff, timeouts and the circuit breaker.
- Negative: we own protocol translation between the internal message format and
  each provider API.
- Negative: no built-in integrations (vector stores, tracing backends, provider
  clients); each is an integration point supplied by the host application.
