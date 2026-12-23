"""MCP client adapter: typed errors, lazy import, remote tool import."""

from __future__ import annotations

import subprocess
import sys

from orchestrator.mcp_client import MCPError, MCPProtocolError, MCPTransportError
from orchestrator.resilience import RetryableError


def test_core_does_not_import_mcp() -> None:
    # A fresh interpreter: this process may already have imported the SDK.
    code = (
        "import sys, orchestrator, orchestrator.mcp_client; "
        "bad = [m for m in ('mcp', 'jsonschema') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], check=False)
    assert done.returncode == 0


def test_error_hierarchy() -> None:
    assert issubclass(MCPTransportError, RetryableError)
    assert issubclass(MCPProtocolError, MCPError)
    assert not issubclass(MCPError, RetryableError)
    assert not issubclass(MCPProtocolError, RetryableError)
