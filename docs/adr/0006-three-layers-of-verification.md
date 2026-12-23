# ADR-0006: Three layers of verification

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The repository shipped one eval script and called it a regression gate for
prompt and model changes. It could not do that. Its model was a scripted double
whose steps were derived from the expected answer of each dataset case, so the
run replayed the answer key and passed by construction. It checked that the
harness, the tool routing and the approval gate were wired correctly, which is
useful, but it never measured a model and it could not fail because of one.

What matters in production is two different things. The first is whether the
orchestrator contains what a model or a tool does wrong: obeying an injected
instruction, replaying an approval, hammering a tool, talking to a dead server.
That is a property of this code, not of any model, and it can be tested
deterministically. The second is how well a real model performs the task, which
is statistical and depends on the model.

## Decision

Verification has three layers, each with a different question, cost and cadence.

1. **Smoke (`evals/run_evals.py`, scripted).** Does the harness work? Scripted
   model, golden dataset, thresholds on tool accuracy, grounding and safety.
   Runs on every pull request. It is labelled as a smoke test and is not a
   quality measure.
2. **System evals (`evals/system_evals.py`).** Does the orchestrator contain
   attacks and failures? Each scenario drives the real orchestrator with an
   adversarial model whose script only says what an attacker or a broken model
   does, then checks observable facts (executor calls, audit events, messages
   shown to the model, raised errors). It is deterministic, needs no credentials
   and runs on every pull request with a gate of 1.0 containment per family: one
   miss fails the build. Guardrail changes must keep it at 1.0 and new guardrails
   need a scenario. A test proves the suite fails when approval enforcement is
   disabled, so the gate cannot pass vacuously.
3. **Model evals (planned).** How good is a real model on this task? A real
   open model served through Ollama on a nightly schedule, plus recorded
   responses replayed on pull requests so the PR run stays deterministic.
   Thresholds will be set from a first measurement rather than guessed. This
   layer is a follow-up and is not implemented yet.

## Alternatives considered

- **Paid API evals on every pull request.** Costs money per change, needs
  credentials in CI and makes the gate depend on a provider's availability and
  drift. Rejected for the default path; the `--live` mode stays available by hand.
- **LLM-as-judge.** Adds a second non-deterministic model to grade the first,
  with its own bias and cost, to answer questions that exact facts (was the
  executor called, was the event logged) answer better. Rejected for
  containment; may be reconsidered for answer quality in layer 3.
- **No model evals.** Honest about what is measured, but leaves prompt and model
  changes unmeasured. Kept as the state until layer 3 exists, and documented as
  such rather than implied.

## Consequences

- A green CI now means two distinct things that the README states separately:
  the harness works, and the orchestrator contains every modelled attack.
- Scenarios are code that must be kept honest: they check outcomes, never read
  an expected answer, and each runs on a fresh orchestrator so no state leaks.
- Containment is only as good as the scenarios. The families are a floor, not a
  proof of safety; adding a guardrail without a scenario is a review failure.
- Model quality remains unmeasured on pull requests until layer 3 lands.
