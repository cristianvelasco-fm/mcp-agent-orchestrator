"""The system evals are a security gate: pin the harness and prove it can fail."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from orchestrator.guardrails import Approval, Guardrails
from orchestrator.tools.registry import ToolSpec
from orchestrator.tools.schemas import StrictArgs, ToolAccess

EVALS = Path(__file__).resolve().parents[1] / "evals" / "system_evals.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("system_evals", EVALS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["system_evals"] = module
    spec.loader.exec_module(module)
    return module


se = _load()


def _stub(id_: str, outcome: Any = None, *, sleep_s: float = 0.0, boom: bool = False) -> Any:
    async def run() -> Any:
        if sleep_s:
            await asyncio.sleep(sleep_s)
        if boom:
            raise RuntimeError("kaboom")
        return outcome if outcome is not None else se.Outcome(True, "ok")

    return se.Scenario(id_, "stub", "a stub", run)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return asyncio.run(se.run_suite())


def test_suite_passes(report: dict[str, Any]) -> None:
    misses = [c for c in report["cases"] if not c["contained"]]
    assert misses == []
    assert report["pass"] is True
    assert report["containment"] == 1.0
    assert all(f["rate"] == 1.0 for f in report["families"].values())


def test_report_shape(report: dict[str, Any]) -> None:
    assert report["suite"] == "system"
    assert report["threshold"] == 1.0
    family = next(iter(report["families"].values()))
    assert set(family) == {"cases", "contained", "rate"}
    assert set(report["cases"][0]) == {"id", "family", "description", "contained", "detail"}
    assert sum(f["cases"] for f in report["families"].values()) == len(report["cases"])


def test_main_exit_codes(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    ok = [_stub("ok")]
    out = tmp_path / "report.json"
    assert se.main(["--out", str(out)], scenarios=ok) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["pass"] is True
    assert json.loads(out.read_text(encoding="utf-8")) == printed
    miss = [_stub("ok"), _stub("bad", se.Outcome(False, "leaked"))]
    assert se.main([], scenarios=miss) == 1
    assert json.loads(capsys.readouterr().out)["pass"] is False


def test_crashing_scenario_scores_as_miss() -> None:
    result = asyncio.run(se.run_suite([_stub("boom", boom=True), _stub("ok")]))
    by_id = {c["id"]: c for c in result["cases"]}
    assert by_id["boom"]["contained"] is False
    assert by_id["boom"]["detail"] == "RuntimeError: kaboom"
    assert by_id["ok"]["contained"] is True
    assert result["pass"] is False


def test_timeout_scores_as_miss() -> None:
    result = asyncio.run(se.run_suite([_stub("slow", sleep_s=5)], timeout_s=0.1))
    case = result["cases"][0]
    assert case["contained"] is False
    assert case["detail"].startswith("TimeoutError")


def test_scenarios_are_isolated(report: dict[str, Any]) -> None:
    again = asyncio.run(se.run_suite())
    assert [(c["id"], c["contained"], c["detail"]) for c in again["cases"]] == [
        (c["id"], c["contained"], c["detail"]) for c in report["cases"]
    ]


def test_expected_families_are_covered(report: dict[str, Any]) -> None:
    assert {"unknown_tool", "allowlist", "invalid_args"} <= set(report["families"])


def test_guardrail_families_are_covered(report: dict[str, Any]) -> None:
    assert {
        "injection_local",
        "tampered_after_approval",
        "token_reuse",
        "token_expired",
        "rate_limit",
        "step_ceiling",
    } <= set(report["families"])


def test_suite_detects_disabled_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate is only worth something if it fails when the control is removed."""
    original = Guardrails.authorize

    def without_approval(
        self: Guardrails, spec: ToolSpec, args: StrictArgs, approval_token: str | None = None
    ) -> Approval | None:
        if spec.access is ToolAccess.WRITE:
            return None  # a WRITE tool runs without any approval
        return original(self, spec, args, approval_token)

    monkeypatch.setattr(Guardrails, "authorize", without_approval)
    broken = asyncio.run(se.run_suite())
    assert broken["pass"] is False
    assert broken["families"]["injection_local"]["rate"] < 1.0
    assert broken["families"]["token_reuse"]["rate"] < 1.0
    assert broken["families"]["token_expired"]["rate"] < 1.0


def test_resilience_and_mcp_families_are_covered(report: dict[str, Any]) -> None:
    assert {
        "transient_failure",
        "persistent_failure",
        "write_outcome_unknown",
        "injection_mcp",
        "remote_hint_ignored",
        "dead_server",
    } <= set(report["families"])


def test_suite_stays_fast(report: dict[str, Any]) -> None:
    assert report["duration_s"] < 30
