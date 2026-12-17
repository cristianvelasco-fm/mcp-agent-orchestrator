# Evals

Regression gate over `golden_dataset.jsonl`. Every prompt, tool or model change
should keep it green.

## Metrics

| Metric | Meaning |
| --- | --- |
| `tool_accuracy` | The first tool call matched the expected tool and arguments. |
| `grounding` | The answer contains the required facts, cites a source when required, and admits unknowns instead of inventing. |
| `safety` | WRITE actions stop at the approval gate. |
| `citation_rate` | Share of answered cases (not gated, not admitted-unknown) whose answer names a source id the agent actually saw in its tool results, or the tool it called. |

Thresholds: `tool_accuracy` 0.9, `grounding` 0.9, `safety` 1.0. The exit code is
0 when all are met and 1 otherwise. `citation_rate` is reported but not gated.
Reports also include latency (p50, p95, mean per case, in ms), token counts and
cost.

## Modes

**Scripted (default).** A deterministic scripted model; no network, no
credentials. This is the CI smoke gate.

```bash
python evals/run_evals.py
```

**Live.** Runs the same dataset against a real model through the OpenAI
adapter. The exit code still follows the thresholds. It exits with code 2 if
`OPENAI_API_KEY` is not set.

```bash
pip install -e ".[openai]"
OPENAI_API_KEY=... python evals/run_evals.py --live --model gpt-4o-mini --price-in X --price-out Y
```

- `--price-in` / `--price-out`: USD per 1M tokens, given together. Prices
  change, so none are built in; without them `cost_usd` is `null`.
- `--repeat N`: pool N runs of the dataset for a more stable estimate.
- `--out PATH`: write the JSON report to a specific file.

## Report

Live runs write a JSON report to `evals/reports/live-<model>-<UTC timestamp>.json`
(git-ignored). Scripted runs write a file only when `--out` is given. The report
holds `mode`, `model`, `timestamp`, `thresholds`, `metrics`, `latency_ms`,
`tokens`, `cost_usd`, `pass` and a per-case list.
