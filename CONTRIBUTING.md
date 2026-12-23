# Contributing

Thanks for your interest in mcp-agent-orchestrator. This guide covers local setup,
the checks a change must pass, and how changes are proposed.

## Development setup

You need Python 3.11 or 3.12.

```bash
pip install -e ".[dev,mcp]"
pre-commit install   # ruff and mypy run on every commit
```

## Running checks

CI runs exactly these commands; run them before opening a pull request:

```bash
ruff check .
ruff format --check .
mypy
pytest -q --cov
python evals/run_evals.py
python evals/system_evals.py
python examples/approval_flow.py
pytest -q -m mcp                    # needs the mcp extra
python examples/mcp_walkthrough.py
```

## Evals

The scripted evals (`python evals/run_evals.py`) run offline against the golden
dataset in `evals/golden_dataset.jsonl`. They are a smoke test of the harness: the
exit code follows metric thresholds and CI runs them on every pull request.

The system evals (`python evals/system_evals.py`) measure whether the orchestrator
contains attacks and failures. A guardrail change must keep them at 1.0, and every
new guardrail needs a scenario there.

`--live` mode runs the same dataset against a real model. It is optional, needs
the `openai` extra and an `OPENAI_API_KEY`, costs money, and is never run in CI.
Metrics, flags and the report format are in [`evals/README.md`](evals/README.md).

## Safety model

Guardrails, the approval gate and tool permissions are the core of this project.
A change that touches them (allowlists, rate limits, READ/WRITE separation,
context fencing, approval tokens, audit logging) must:

- include tests for the failure cases, not only the happy path: denied calls,
  expired or reused approval tokens, tampered arguments, over-limit sessions;
- add or update a golden-dataset case when it changes agent-visible behavior;
- add a new ADR in [`docs/adr/`](docs/adr/) if it changes a recorded decision,
  for example the action-bound approval in
  [ADR-0002](docs/adr/0002-action-bound-human-approval.md);
- tick "Impact on safety model" in the feature request template when proposing it.

Never weaken a guardrail to make a test or eval pass.

## Workflow

1. Branch from `main` with a descriptive prefix: `feat/...`, `fix/...`,
   `docs/...`, `chore/...`.
2. Make small, atomic commits following
   [Conventional Commits](https://www.conventionalcommits.org/), for example
   `fix(guardrails): reject expired approval token`.
3. Add or update tests for the behavior you change.
4. Open a pull request and fill in the template: Context, Decision, How tested,
   and the Checklist.
5. Wait for CI to be green: lint, mypy, tests on Python 3.11 and 3.12, the
   smoke evals, the system evals and the approval-flow example.

## Architecture decisions

A change that alters the architecture, or the trade-off recorded in an earlier
decision, needs a new ADR in [`docs/adr/`](docs/adr/). Copy the format of an
existing one (Status, Context, Decision, Alternatives considered, Consequences),
use the next number, and add a row to the table in
[`docs/adr/README.md`](docs/adr/README.md).

## Changelog

Add a line under `[Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md) for every
user-visible change, following [Keep a Changelog](https://keepachangelog.com/).

## Security

Do not report vulnerabilities in public issues or pull requests. Follow
[`SECURITY.md`](SECURITY.md) instead.
