"""Bonus C — standalone MCP server as a Databricks App (streamable-HTTP transport).

The GIVEN `tools/mcp_server.py` runs the *stdio* transport (`mcp.run()`), which
only works when the agent spawns it as a subprocess. For a long-lived, remotely
reachable tool service we reuse the **exact same tool definitions** but serve
them over HTTP instead.

Deploy as a Databricks App:

    databricks apps create cs4603-mcp-tools
    databricks sync . /Workspace/Users/<you>/cs4603-mcp-tools
    databricks apps deploy cs4603-mcp-tools \
        --source-code-path /Workspace/Users/<you>/cs4603-mcp-tools

The agent then connects to `https://<app-url>/mcp` over streamable HTTP with a
bearer token (see `agent/graph.py::load_mcp_tools` + `MCP_SERVER_URL`).
"""

from __future__ import annotations

import os
import sys

# Make both layouts importable:
#  * repo checkout:  `from tools.mcp_server import mcp` (tools/ is at the repo root)
#  * flat App bundle: `from mcp_server import mcp`      (mcp_server.py is a sibling)
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)  # flat bundle
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))  # repo root

try:
    from tools.mcp_server import mcp  # noqa: E402 — reuse the GIVEN tool definitions
except ModuleNotFoundError:  # flat Databricks App bundle
    from mcp_server import mcp  # noqa: E402

if __name__ == "__main__":
    # Databricks Apps injects the port via $DATABRICKS_APP_PORT (default 8000).
    # Set it on the FastMCP settings directly (env vars are read at import time,
    # which is too late once `mcp` is already constructed).
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = int(os.environ.get("DATABRICKS_APP_PORT", "8000"))
    mcp.run(transport="streamable-http")
