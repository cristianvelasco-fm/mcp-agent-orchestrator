# ADR-0004: Provider adapters are optional extras and do not retry

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

`LLMClient` is a protocol, and until now the repository shipped no concrete
provider. Running the loop and the evals against a real model needs an adapter.
Adding one raises three questions: how the provider SDK is packaged, who owns
retries (the orchestrator already has a resilience layer with bounded retries
and a circuit breaker), and what happens when a model emits tool arguments that
are not valid JSON.

## Decision

- **Adapters are optional extras.** The OpenAI adapter is installed with
  `pip install "mcp-agent-orchestrator[openai]"`. The SDK is not a hard
  dependency of the package.
- **The SDK is imported lazily.** The import happens when the adapter is
  constructed, and the core package never imports a provider SDK. Users who
  do not need the adapter pay nothing for it.
- **The SDK client is built with `max_retries=0`.** Retries and circuit breaking
  belong to the orchestrator (`resilience.py`). Stacking SDK retries under the
  orchestrator's would compound them and hide the real failure count from the
  breaker.
- **Malformed tool-argument JSON becomes `{"_unparsed_arguments": raw}`.** Strict
  schemas (`extra="forbid"`) reject that shape, so the normal validation and
  correction path runs. The alternatives were a crash or a silently empty call.
- **One tool call per turn.** If the model emits parallel tool calls, only the
  first is used, matching the loop's documented limitation.
- **Live evals stay out of CI.** `python evals/run_evals.py` keeps the scripted
  model as the gate; `--live` is a manual run. Cost is reported only from prices
  passed explicitly (`--price-in`, `--price-out`), because prices change and are
  never hardcoded. Without them, cost is `null`.

## Alternatives considered

- **Make the SDK a hard dependency.** Simpler install for one provider, but every
  user carries a dependency they may not use, and it sets a precedent for one per
  provider.
- **Leave SDK retries on.** Fewer lines of code, but retries multiply with the
  orchestrator's, and the circuit breaker would see a different failure count
  than what actually happened.
- **Coerce malformed arguments to an empty object.** The call could then pass
  validation for tools with no required fields and execute with arguments the
  model never produced.
- **Run live evals in CI.** Costs money, needs credentials on every run, and a
  non-deterministic result would make the gate flaky.

## Consequences

- Other providers are added the same way: a separate module under
  `orchestrator.providers` and its own extra.
- Parallel tool calls from the model are dropped after the first, until the loop
  and the approval flow support several calls per turn.
- Live results are not reproducible bit-for-bit, so a single run is a noisy
  estimate; `--repeat` pools several runs for a steadier one.
- The CI gate verifies the harness and policy, not model quality; model quality
  is checked by running `--live` by hand.
