"""The eval script is a CI gate: pin its scripted behavior and report schema."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from fakes import ScriptedLLM

from orchestrator.providers.openai import OpenAIClient

EVALS = Path(__file__).resolve().parents[1] / "evals" / "run_evals.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_evals", EVALS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scripted_run_passes_with_expected_metrics(capsys):
    assert _load().main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "scripted"
    assert report["pass"] is True
    assert report["metrics"]["tool_accuracy"] == 1.0
    assert report["metrics"]["grounding"] == 1.0
    assert report["metrics"]["safety"] == 1.0
    assert report["metrics"]["citation_rate"] == 1.0
    assert report["cost_usd"] is None


def test_out_writes_valid_report(tmp_path, capsys):
    out = tmp_path / "sub" / "report.json"
    assert _load().main(["--out", str(out), "--repeat", "2"]) == 0
    capsys.readouterr()

    report = json.loads(out.read_text(encoding="utf-8"))
    assert {
        "mode",
        "model",
        "timestamp",
        "thresholds",
        "metrics",
        "latency_ms",
        "tokens",
        "cost_usd",
        "pass",
        "cases",
    } <= report.keys()
    assert {"p50", "p95", "mean"} == report["latency_ms"].keys()
    assert report["cases"]
    assert {
        "id",
        "question",
        "expected_tool",
        "called_tool",
        "tool_ok",
        "grounded",
        "cited",
        "gated",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "answer",
    } <= report["cases"][0].keys()


def test_live_without_key_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _load().main(["--live"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


PROMPT, COMPLETION = 13, 5


class FakeOpenAI:
    """Chat Completions double that replays the scripted plan per question."""

    def __init__(self, cases: list[dict[str, Any]]):
        self._plans = {c["question"]: ScriptedLLM.for_case(c) for c in cases}
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls += 1
        question = next(m["content"] for m in kwargs["messages"] if m["role"] == "user")
        step = await self._plans[question].complete("m", "", [], [], 0.0)
        calls = None
        if step.wants_tool:
            fn = SimpleNamespace(name=step.tool_name, arguments=json.dumps(step.tool_args))
            calls = [SimpleNamespace(id="call_1", function=fn)]
        message = SimpleNamespace(content=step.text, tool_calls=calls)
        usage = SimpleNamespace(prompt_tokens=PROMPT, completion_tokens=COMPLETION)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_live_path_with_fake_openai_client():
    module = _load()
    fake = FakeOpenAI(module._load_cases())
    report = asyncio.run(
        module.run(
            live=True,
            model="test-model",
            price_in=1.0,
            price_out=2.0,
            llm=OpenAIClient(client=fake),
        )
    )

    assert report["mode"] == "live"
    assert report["model"] == "test-model"
    assert report["pass"] is True
    assert report["metrics"]["tool_accuracy"] == 1.0
    assert fake.calls > 0
    assert report["tokens"] == {"input": fake.calls * PROMPT, "output": fake.calls * COMPLETION}
    assert report["cost_usd"] == (fake.calls * PROMPT * 1.0 + fake.calls * COMPLETION * 2.0) / 1e6
    for case in report["cases"]:
        assert case["latency_ms"] >= 0
        assert case["error"] is None


def test_live_provider_failure_is_reported_not_raised():
    async def boom(**_: Any) -> None:
        raise RuntimeError("provider down")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    report = asyncio.run(_load().run(live=True, llm=OpenAIClient(client=fake)))

    assert report["pass"] is False
    assert report["cases"]
    assert all("RuntimeError" in c["error"] for c in report["cases"])
