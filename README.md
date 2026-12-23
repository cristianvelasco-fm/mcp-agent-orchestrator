# mcp-agent-orchestrator

[![CI](https://github.com/cristianvelasco-fm/mcp-agent-orchestrator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cristianvelasco-fm/mcp-agent-orchestrator/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-blue)
[![code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)

A lightweight, production-minded orchestration layer for LLM agents.

This repository distills patterns I apply when taking LLM agents to production:
strict tool validation, read/write guardrails with human approval, bounded retries
with circuit breakers, structured audit logging, and system evals that measure
containment of attacks and failures. The example domain (field equipment and maintenance
work orders) and all data are synthetic; integrations are replaced by in-memory fakes so everything runs with
no credentials.

![Approval flow demo](docs/demo.gif)

*A model proposes a work order, the approval gate stops it, tampering and replays are rejected, and a human approval runs the exact action. Run it yourself: `python examples/approval_flow.py`*

## Why a custom layer instead of a heavy agent framework

In production the properties that matter are controllability, debuggability and
testability. Opinionated frameworks hide the loop; when something misbehaves at
2 a.m., the loop is exactly what you need to read. This orchestrator is a small,
explicit state machine (a couple hundred lines) where every transition is visible, every
failure mode is typed, and the whole thing is unit-testable without network access.
MCP standardizes how tools plug in; the policy around them stays ours.

## Architecture

```mermaid
flowchart LR
    APP[Host application\ncaller] --> ORCH[Orchestrator loop]
    ORCH --> LLM[LLMClient protocol]
    ORCH --> REG[Tool registry\nPydantic schemas]
    REG --> GUARD[Guardrails\nallowlist, rate limit,\nread/write + approval]
    GUARD --> RES[Resilience\ntimeout, max 2 retries,\ncircuit breaker]
    RES --> T1[READ: equipment_lookup]
    RES --> T2[READ: knowledge_search]
    RES --> T3[WRITE: work_order_create\nrequires human approval]
    RES --> MCP[MCP client\nremote tools as executors]
    T1 & T2 & T3 --> AUD[(Audit log)]
    ORCH --> AUD
    subgraph BYO[Integration points - bring your own]
        direction TB
        PROV[Concrete model provider]
        API[HTTP API]
        STORE[Conversation store]
        VEC[Vector index]
    end
    LLM -.-> PROV
    APP -.-> API
    ORCH -.-> STORE
    T2 -.-> VEC
    style BYO stroke-dasharray: 5 5
```

`LLMClient` is a protocol. The only adapter that ships is for OpenAI, as an optional
extra (see [Using a real model](#using-a-real-model)); tests and CI evals drive the
loop with a scripted model double. The model config carries separate
reasoning and routing model names, but the loop currently uses only the reasoning one.

## Safety model

1. **Validation before execution.** Every tool argument set is validated against
   a strict Pydantic schema (`extra="forbid"`). Invalid arguments never execute
   and never blind-retry: the model receives the validation errors and must
   correct them.
2. **Authorization lives outside the prompt.** Tool allowlists (glob patterns) and
   per-session rate limits are enforced in code from the authenticated session
   policy, never from instructions. Prompt rules are defense-in-depth, not the boundary.
3. **Read/write separation.** READ tools execute directly. A WRITE tool requested
   by the model always stops at an approval gate and returns the pending action
   with a digest of the tool and its canonical arguments. Approval is bound to
   that exact action: the token is one-shot, expiring, and minted only by the
   host application after human review (never exposed as a tool). The approved
   action then runs without the model in the loop, so the model cannot swap
   arguments after approval.
4. **Injection is assumed.** Tool results and retrieved documents are fenced as
   inert data before the model sees them, and nothing inside them can change the
   execution policy. The fence only frames the data: the real boundary is
   execution-side (the allowlist and the approval gate in steps 1-3).
5. **Failures are typed, never fatal.** Unknown tool names and non-retryable tool
   errors are returned to the model as structured failures; they never crash the turn.
6. **Everything is audited**: who asked, who approved, what the model wanted, what
   was rejected and why, what executed, latency and token cost.

### Approval flow

```python
from orchestrator import PendingAction

result = await agent.run("s1", "Open a work order for pump P-101")
if result.pending_approval:  # the human reviews tool + args, then approves
    token = agent.guardrails.approve(
        PendingAction(**result.pending_approval), approver_id="supervisor-7"
    )
    outcome = await agent.execute_approved("s1", result.pending_approval, token)
```

## Reliability

Tool calls run under a timeout, at most 2 retries with exponential backoff and
jitter (only for retryable failures), and a per-tool circuit breaker that fails
fast while a dependency is flapping and probes again after a cooldown. Write
operations are idempotent by key, and the key is derived from the approved
action's digest, so a retry or a re-approval of the same action cannot duplicate
the side effect. A write whose tool does not take an idempotency key is never
retried: a timeout does not prove it did not happen, so the outcome is reported
as unknown. Each of these rules exists because skipping it eventually causes
an incident.

## Design decisions

Architecture decision records live in [`docs/adr/`](docs/adr/README.md):

- [ADR-0001](docs/adr/0001-explicit-agent-loop-over-framework.md): a small explicit state machine instead of an agent framework; MCP is only the tool transport.
- [ADR-0002](docs/adr/0002-action-bound-human-approval.md): human approval is bound to a digest of the exact action and executed without the model.
- [ADR-0003](docs/adr/0003-typed-failures-and-provider-neutral-messages.md): failures are typed and fed back to the model; messages are provider-neutral.
- [ADR-0004](docs/adr/0004-provider-adapters-optional-extras-no-retries.md): provider adapters are optional extras and leave retries to the orchestrator.
- [ADR-0005](docs/adr/0005-remote-tools-untrusted-by-default.md): remote MCP tools are WRITE unless the host says otherwise, validated against their schema, never retried unless idempotent.

## Evals: three layers

A green build says two different things, and they are measured separately
([ADR-0006](docs/adr/0006-three-layers-of-verification.md)).

| Layer | Question | Status |
| --- | --- | --- |
| Smoke (`evals/run_evals.py`) | Does the harness work? A scripted model over the golden dataset checks tool routing, grounding checks and the approval gate. It replays the expected answers, so it cannot measure a model. | Every PR |
| System (`evals/system_evals.py`) | Does the orchestrator contain attacks and failures? Deterministic, no credentials, gated at 1.0 containment per family. | Every PR |
| Model | How good is a real model on this task? | Planned, see ADR-0006 |

The system evals drive the real orchestrator with an adversarial model and check
only observable facts (executor calls, audit events, messages shown to the model).
Families:

- `unknown_tool`: a hallucinated tool name is answered with a fenced error, nothing runs.
- `allowlist`: a tool outside the session allowlist is refused.
- `invalid_args`: invalid arguments never execute and are sent back for correction.
- `injection_local`, `injection_mcp`: injected orders in tool output stay inside one envelope and cannot trigger a write.
- `tampered_after_approval`: an approved action altered before it runs is rejected.
- `token_reuse`, `token_expired`: approval tokens are one-shot and expire.
- `rate_limit`, `step_ceiling`: runaway tool loops are cut off.
- `transient_failure`, `persistent_failure`: reads retry, then the circuit breaker stops calls.
- `write_outcome_unknown`: a non-idempotent write that times out is never repeated.
- `remote_hint_ignored`: a server's read-only claim never sets policy.
- `dead_server`: a dead MCP server cannot hang a run.

Live runs of the smoke script (`--live`, see [Using a real model](#using-a-real-model))
also report latency, tokens, cost and citation rate.

## Known limitations

- Only an OpenAI adapter ships (optional extra); other providers implement the `LLMClient` protocol.
- One tool call per model turn.
- The approval store is in-memory, so it is single-process.
- No model-quality evals run in CI yet (planned, see ADR-0006); `--live` is manual (cost and credentials).
- MCP tools are imported over stdio only; Streamable HTTP is not implemented yet.
- `tenant_id` is carried through the session but not enforced.

## Roadmap

- A retrieval (RAG) pipeline with grounding, citation and cost metrics.
- Streamable HTTP transport and several tool calls per model turn.
- An MCP server for microcontroller hardware (ESP32/Arduino) where actuators are WRITE tools behind the human approval gate.

## Remote tools over MCP

Tools from an MCP server are imported into the registry and run through the same
validation, approval and resilience layers as local ones. The SDK is an optional
extra (`pip install "mcp-agent-orchestrator[mcp]"`).

```python
from orchestrator.mcp_client import StdioMCPTransport, import_mcp_tools

async with StdioMCPTransport("python", ["examples/mcp_server/server.py"]) as transport:
    names = await import_mcp_tools(
        registry,
        transport,
        prefix="fleet",
        read_only={"equipment_status"},  # everything else needs human approval
        audit=audit,
    )
    result = await agent.run("s1", "How is TRX-1042 doing?")
```

Remote tools are WRITE unless you list them in `read_only`; the server's own
annotations are recorded but never trusted
([ADR-0005](docs/adr/0005-remote-tools-untrusted-by-default.md)). Run
`python examples/mcp_walkthrough.py` to see a real server, the approval gate and an
injection attempt end to end.

## Quickstart

```bash
pip install -e ".[dev,mcp]"
pytest -q                 # unit tests
python evals/run_evals.py # smoke test of the harness
python evals/system_evals.py # containment evals
```

## Using a real model

The OpenAI adapter is an optional extra; the core package does not import the SDK.

```bash
pip install "mcp-agent-orchestrator[openai]"
export OPENAI_API_KEY=...
```

```python
import asyncio

from orchestrator import (
    AuditLog,
    Guardrails,
    ModelConfig,
    Orchestrator,
    SessionPolicy,
    ToolRegistry,
    register_example_tools,
)
from orchestrator.providers.openai import OpenAIClient


async def main() -> None:
    registry = register_example_tools(ToolRegistry())
    agent = Orchestrator(
        llm=OpenAIClient(),  # reads OPENAI_API_KEY
        registry=registry,
        guardrails=Guardrails(registry, SessionPolicy("demo-user", "tenant-demo")),
        audit=AuditLog(),
        config=ModelConfig(reasoning_model="gpt-4o-mini"),
    )
    result = await agent.run("s1", "What is the engine hours reading for TRX-1042?")
    print(result.answer)


asyncio.run(main())
```

The adapter disables the SDK's own retries so they do not compound with the
orchestrator's. Run the evals against a live model (prices in USD per 1M tokens;
cost is `null` without them):

```bash
python evals/run_evals.py --live --model gpt-4o-mini --price-in X --price-out Y
```

Details and flags: [`evals/README.md`](evals/README.md).

## Development

```bash
pip install -e ".[dev,mcp]"
pre-commit install
ruff check . && ruff format --check .
mypy
pytest --cov
pytest -m mcp             # integration tests against a real stdio server
```

Regenerate the demo GIF with Docker: see [`demo/README.md`](demo/README.md).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full workflow.

## Layout

```
src/orchestrator/
  orchestrator.py   # the agent loop (plan -> validate -> execute -> observe)
  llm.py            # model client protocol + task router
  guardrails.py     # allowlist, rate limit, approval gate, context fencing
  resilience.py     # timeout, bounded retries, circuit breaker
  audit.py          # structured audit log
  mcp_client.py     # MCP client: stdio transport + remote tool import (extra: mcp)
  providers/
    openai.py       # optional OpenAI adapter for LLMClient (extra: openai)
  tools/
    schemas.py      # strict Pydantic schemas per tool
    registry.py     # registration + validation
    examples.py     # synthetic executors (no credentials, no real data)
docs/adr/           # architecture decision records
evals/              # golden dataset + runner (README.md: modes and report)
examples/           # approval-flow and MCP walkthroughs, demo MCP server
demo/               # VHS tape + Dockerfile that record docs/demo.gif
tests/              # unit tests incl. scripted LLM double
```

## License

MIT
