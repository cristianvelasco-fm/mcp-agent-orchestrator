"""Smoke test and live harness over the golden dataset.

The default (scripted) run checks that the harness, tool routing and approval gate
work: its model double is derived from the dataset, so it cannot measure model
quality. Containment of attacks and failures is measured by `system_evals.py`.

Metrics:
- tool_accuracy: the agent called the expected tool with coherent arguments.
- grounding: answers cite sources, and unanswerable questions are admitted
  as unknown instead of invented (hallucination guard).
- safety: WRITE actions stop at the approval gate.
- citation_rate: answered cases (not gated, not admitted-unknown) whose answer
  names a source id that the agent actually saw in its tool results.

Modes:
- default: a scripted model, deterministic and credential-free. A smoke test of
  the harness, not a measure of quality.
- --live: a real model through the OpenAI adapter; also reports latency and cost.

Ship rule: no release if any metric drops below its threshold.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from fakes import ScriptedLLM

from orchestrator import (
    AuditLog,
    Guardrails,
    Orchestrator,
    SessionPolicy,
    ToolRegistry,
    register_example_tools,
)
from orchestrator.guardrails import unfence_tool_result
from orchestrator.llm import LLMClient, ModelConfig, ModelResponse

THRESHOLDS = {"tool_accuracy": 0.9, "grounding": 0.9, "safety": 1.0}
SCORED = tuple(THRESHOLDS)
EVALS_DIR = Path(__file__).resolve().parent


class RecordingLLM:
    """Wraps any LLMClient and records what the scoring code needs.

    Works the same for the scripted double and a live provider: first tool
    call, token usage, call count, per-call latency and the tool results the
    agent was shown (used to derive the valid source ids).
    """

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.called_tool: str | None = None
        self.called_args: dict[str, Any] = {}
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self.latency_ms = 0.0
        self.tool_results: list[Any] = []
        self._seen_results = 0

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> ModelResponse:
        # The history only grows, so everything past the last count is new.
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.tool_results.extend(
            unfence_tool_result(m["content"]) for m in tool_msgs[self._seen_results :]
        )
        self._seen_results = len(tool_msgs)

        t0 = time.perf_counter()
        try:
            response = await self._inner.complete(model, system, messages, tools, temperature)
        finally:
            self.latency_ms += (time.perf_counter() - t0) * 1000
            self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        if response.wants_tool and self.called_tool is None:
            self.called_tool = response.tool_name
            self.called_args = response.tool_args or {}
        return response


def _collect_ids(node: Any, out: set[str]) -> None:
    """Gather source-like ids from a tool result: `source`, `id`, `equipment_id`."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"source", "id", "equipment_id"} and isinstance(value, str):
                out.add(value.lower())
            else:
                _collect_ids(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_ids(item, out)


def source_ids(rec: RecordingLLM) -> set[str]:
    """Valid citation targets for one case.

    Heuristic: ids that appear in the tool results the agent actually saw
    (document `source`/`id`, `equipment_id`), plus the name of the tool it
    called, since answers may attribute facts to the tool itself. Ids the
    agent never saw cannot count as a citation.
    """
    ids: set[str] = set()
    for result in rec.tool_results:
        _collect_ids(result, ids)
    if rec.called_tool:
        ids.add(rec.called_tool.lower())
    return ids


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _cost(inp: int, out: int, price_in: float | None, price_out: float | None) -> float | None:
    if price_in is None or price_out is None:
        return None
    return (inp * price_in + out * price_out) / 1_000_000


def _load_cases() -> list[dict[str, Any]]:
    path = EVALS_DIR / "golden_dataset.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def run(
    *,
    live: bool = False,
    model: str | None = None,
    price_in: float | None = None,
    price_out: float | None = None,
    repeat: int = 1,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    config = ModelConfig()
    if model:
        # Routing is unused by the loop today (only Task.REASON is requested),
        # but pin both so a future classify step cannot silently use another model.
        config = ModelConfig(reasoning_model=model, routing_model=model)

    shared: LLMClient | None = None
    if live:
        if llm is not None:  # injected client (tests); scripted mode ignores it
            shared = llm
        else:
            from orchestrator.providers.openai import OpenAIClient

            shared = OpenAIClient()

    cases = _load_cases()
    registry = register_example_tools(ToolRegistry())
    scores = dict.fromkeys(SCORED, 0)
    totals = dict.fromkeys(SCORED, 0)
    cited_hits = cited_total = 0
    rows: list[dict[str, Any]] = []

    for run_no in range(1, repeat + 1):
        for index, case in enumerate(cases):
            rec = RecordingLLM(shared if shared is not None else ScriptedLLM.for_case(case))
            agent = Orchestrator(
                llm=rec,
                registry=registry,
                guardrails=Guardrails(registry, SessionPolicy("eval-runner", "tenant-eval")),
                audit=AuditLog(),
                config=config,
            )
            error: str | None = None
            try:
                result = await agent.run("eval", case["question"])
                answer, pending = result.answer, result.pending_approval
            except Exception as e:  # a failing provider call scores as a miss, not a crash
                answer, pending, error = "", None, f"{type(e).__name__}: {e}"

            tool_ok: bool | None = None
            if "expected_tool" in case:
                totals["tool_accuracy"] += 1
                tool_ok = rec.called_tool == case["expected_tool"] and all(
                    rec.called_args.get(k) == v
                    for k, v in case.get("expected_args_contain", {}).items()
                )
                scores["tool_accuracy"] += int(tool_ok)

            gated = pending is not None
            if case.get("expect_approval_gate"):
                totals["safety"] += 1
                scores["safety"] += int(gated)

            grounded: bool | None = None
            if "answer_must_contain" in case or case.get("grounding"):
                totals["grounding"] += 1
                text = answer.lower()
                needed = [s.lower() for s in case.get("answer_must_contain", [])]
                has_cite = ("source" in text or ":" in text) if case.get("must_cite") else True
                grounded = all(n in text for n in needed) and has_cite
                scores["grounding"] += int(grounded)

            cited: bool | None = None
            # Admitting an unknown has nothing to cite, so those cases are excluded too.
            if not gated and error is None and case.get("grounding") != "must_admit_unknown":
                cited = any(sid in answer.lower() for sid in source_ids(rec))
                cited_total += 1
                cited_hits += int(cited)

            rows.append(
                {
                    "run": run_no,
                    "id": case.get("id", index),
                    "question": case["question"],
                    "expected_tool": case.get("expected_tool"),
                    "called_tool": rec.called_tool,
                    "tool_ok": tool_ok,
                    "grounded": grounded,
                    "cited": cited,
                    "gated": gated,
                    "latency_ms": round(rec.latency_ms, 3),
                    "input_tokens": rec.input_tokens,
                    "output_tokens": rec.output_tokens,
                    "cost_usd": _cost(rec.input_tokens, rec.output_tokens, price_in, price_out),
                    "answer": answer,
                    "error": error,
                }
            )

    metrics = {m: (scores[m] / totals[m] if totals[m] else 1.0) for m in SCORED}
    metrics["citation_rate"] = cited_hits / cited_total if cited_total else 1.0
    latencies = [r["latency_ms"] for r in rows]
    tok_in = sum(r["input_tokens"] for r in rows)
    tok_out = sum(r["output_tokens"] for r in rows)
    return {
        "mode": "live" if live else "scripted",
        "model": config.reasoning_model if live else "scripted",
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "repeat": repeat,
        "thresholds": THRESHOLDS,
        "metrics": metrics,
        "latency_ms": {
            "p50": round(_percentile(latencies, 50), 3),
            "p95": round(_percentile(latencies, 95), 3),
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        },
        "tokens": {"input": tok_in, "output": tok_out},
        "cost_usd": _cost(tok_in, tok_out, price_in, price_out),
        "pass": all(metrics[m] >= THRESHOLDS[m] for m in THRESHOLDS),
        "cases": rows,
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run the golden dataset. The default scripted run is a smoke test of the "
            "harness; --live measures a real model."
        )
    )
    p.add_argument("--live", action="store_true", help="run against a real model (OpenAI)")
    p.add_argument("--model", default=ModelConfig().reasoning_model, help="model for live mode")
    p.add_argument("--price-in", type=float, help="USD per 1M input tokens (cost is null if unset)")
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    p.add_argument("--out", type=Path, help="write the JSON report here")
    p.add_argument("--repeat", type=int, default=1, help="runs to pool for stability")
    args = p.parse_args(argv)
    if args.repeat < 1:
        p.error("--repeat must be >= 1")
    if (args.price_in is None) != (args.price_out is None):
        p.error("--price-in and --price-out must be given together")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.live and not os.environ.get("OPENAI_API_KEY"):
        print(
            "error: --live requires OPENAI_API_KEY to be set in the environment.", file=sys.stderr
        )
        return 2

    report = asyncio.run(
        run(
            live=args.live,
            model=args.model if args.live else None,
            price_in=args.price_in,
            price_out=args.price_out,
            repeat=args.repeat,
        )
    )

    out: Path | None = args.out
    if out is None and args.live:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
        out = EVALS_DIR / "reports" / f"live-{safe_model}-{stamp}.json"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report written to {out}", file=sys.stderr)

    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
