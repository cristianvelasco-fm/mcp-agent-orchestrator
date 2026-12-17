"""The approval-flow walkthrough doubles as a regression check of the safety model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "approval_flow.py"


def test_approval_flow_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("approval_flow_example", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main(["--pace", "0"]) == 0

    out = capsys.readouterr().out
    for phrase in (
        "pending_approval",
        "pending_action_tampered",
        "approval_does_not_match_action",
        "approval_required",
        "duplicate, same order",
        "Audit trail",
    ):
        assert phrase in out
    assert "\033[" not in out  # not a TTY: no ANSI escapes
