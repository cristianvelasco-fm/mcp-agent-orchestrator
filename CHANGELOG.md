# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional OpenAI adapter (`orchestrator.providers.openai.OpenAIClient`), installed
  with the `openai` extra. The SDK is imported lazily and the core package never
  imports it. Malformed tool-argument JSON is mapped to arguments that strict
  schemas reject, so the normal correction path runs.
- Live eval mode (`python evals/run_evals.py --live`) that runs the golden dataset
  against a real model, with `--model`, `--price-in`, `--price-out`, `--repeat`
  and `--out`. It reports latency (p50, p95, mean), token counts and cost, and
  writes a JSON report to `evals/reports/`. Cost is `null` unless prices are given.
- `citation_rate` eval metric (reported, not gated).
- `evals/README.md` describing metrics, modes and the report.
- ADR-0004: provider adapters are optional extras and do not retry.
- `CONTRIBUTING.md` and `CODEOWNERS`.
- MCP over stdio: `StdioMCPTransport` on the official SDK and `import_mcp_tools`,
  which registers a server's tools as `<prefix>__<name>`. Installed with the `mcp`
  extra; the SDK and `jsonschema` are imported lazily and the core package never
  imports them. Remote tools are WRITE unless listed in `read_only`, and their
  annotations are recorded in the audit log (`tool.imported`) but never trusted.
- Remote tool arguments are validated against the server's JSON Schema (Draft
  2020-12), with `additionalProperties` treated as `false` when the schema does
  not say otherwise.
- Typed MCP errors: `MCPError`, `MCPProtocolError` and `MCPTransportError`
  (retryable). A dead stdio session is never relaunched: later calls fail at once.
- `ToolRegistry.add`, `ToolSpec.retry_safe` and the `tool.outcome_unknown` audit event.
- Demo MCP server (`examples/mcp_server/server.py`) and `examples/mcp_walkthrough.py`.
- ADR-0005: remote tools are untrusted by default.
- System evals (`evals/system_evals.py`): deterministic, credential-free scenarios that
  drive the orchestrator with an adversarial model and measure containment of prompt
  injection, tampered or replayed approvals, rate-limit and step-ceiling abuse, tool
  failures and dead or untrusted MCP servers. CI gates them at 1.0 per family.
- ADR-0006: three layers of verification (smoke, system, model).

### Changed

- The scripted eval run is relabelled as a smoke test of the harness: its model double is
  derived from the dataset, so it never measured a model. The CI step is renamed
  accordingly; behavior is unchanged.
- The evals runner wraps the model client in a shared recording wrapper used by
  both the scripted and live modes.
- Retries are now a property of the tool: READ tools retry up to two times, WRITE
  tools only if they accept an `idempotency_key`. **This also affects local WRITE
  tools without an idempotency key**, which used to be retried and are now attempted
  once; a failure is reported as "outcome unknown", because a timeout does not
  prove the write did not happen.
- `Orchestrator.execute_approved` fills `idempotency_key` for any tool that accepts
  one, local or remote.

### Fixed

- Tool results are now wrapped in a `<tool_result>` envelope before reaching the
  model. Earlier releases documented fencing but sent tool output unwrapped, so
  injected instructions in tool output were not framed as data.

## [0.1.0] - 2026-12-17

### Added

- Explicit agent loop (plan, validate, authorize, execute, observe) with a
  provider-neutral `LLMClient` protocol and task router configuration.
- Tool registry with strict Pydantic schemas (`extra="forbid"`); arguments are
  validated before anything executes.
- MCP adapter exposing remote tools with the same executor signature as local ones.
- Guardrails: tool allowlists, per-session rate limits, READ/WRITE separation and
  context fencing for retrieved content.
- Human approval bound to the exact action: `Guardrails.approve()` mints a
  one-shot, expiring token and `Orchestrator.execute_approved()` runs the
  approved action without the model.
- Resilience layer: timeouts, at most two retries with exponential backoff and
  jitter, and a per-tool circuit breaker.
- Structured audit log, including the approver identity.
- Golden-dataset regression evals (tool accuracy, grounding, approval-gate
  safety) used as a release gate.
- Architecture decision records in `docs/adr/`.
- Tooling: ruff (lint and format), mypy in strict mode, pre-commit hooks, PEP 561
  `py.typed` marker, CI matrix on Python 3.11 and 3.12 with coverage, and
  Dependabot for pip and GitHub Actions.
- `SECURITY.md`, issue forms and a pull request template.
- Runnable approval-flow walkthrough (`examples/approval_flow.py`), exercised in
  CI and pytest, and a reproducible terminal demo recorded with VHS.

### Changed

- **BREAKING:** `Orchestrator.run()` no longer accepts `approval_token`, and
  `SessionPolicy.approval_tokens` is removed. Use `Guardrails.approve()` and
  `Orchestrator.execute_approved()` instead.
- Idempotency keys for write operations are derived from the approved action's
  digest.
- Message protocol is provider-neutral: every assistant turn with tool calls
  precedes its tool messages, linked by `tool_call_id`.
- README: the architecture diagram shows only shipped components plus
  integration points, the evals section states its scope, and known limitations
  and design decisions are documented.

### Fixed

- Unknown tool names and non-retryable executor errors no longer crash the
  turn; they are returned to the model as typed tool errors and are never retried.
- Non-retryable errors now count against the circuit breaker.

### Security

- Approvals can no longer be reused for a different tool or different
  arguments: tokens are bound to a digest of the action, are one-shot and expire.
- The model cannot alter arguments after human approval, because the approved
  action is executed without a model call and is re-validated and re-digested.
- Only the exception type, not its message, is surfaced to the model for
  tool failures.

[Unreleased]: https://github.com/cristianvelasco-fm/mcp-agent-orchestrator/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/cristianvelasco-fm/mcp-agent-orchestrator/releases/tag/v0.1.0
