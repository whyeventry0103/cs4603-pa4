"""MLflow models-from-code definition (Task 2.1).

This is the file MLflow serialises and runs *inside the serving container*. It
must be self-contained in the sense that everything it needs is importable from
the packages shipped via ``code_paths`` (``agent``, ``rag``, ``tools``,
``config.py``) — it must not reference any state that lives only on your laptop
(a local DB, an open file handle, etc.).

Because PA4 uses a **managed Databricks Vector Search index**, the retriever is a
network call authenticated by ``DATABRICKS_HOST`` / ``DATABRICKS_TOKEN``; the
identical ``rag/store.py`` code runs locally and in the container with no change
and no bundled corpus.

Must import cleanly:  python -c "import deployment.agent_model"
"""

from __future__ import annotations

import os

import mlflow

from agent.graph import build_graph, load_bundled_tools
from config import get_chat_llm
from rag.store import get_retriever

# ─── Fail fast on missing configuration ──────────────────────────────────────
# Validate at import time so the serving **Logs** tab shows a clear cause instead
# of a cryptic DEPLOYMENT_FAILED. These are exactly the env vars the endpoint
# injects via secret refs (credentials) and plaintext (Vector Search names).
_REQUIRED = [
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_MODEL",
    "VECTOR_SEARCH_ENDPOINT",
    "VECTOR_SEARCH_INDEX",
]
_missing = [name for name in _REQUIRED if not os.environ.get(name)]
if _missing:
    raise OSError(
        "agent_model.py: missing required environment variables: "
        f"{', '.join(_missing)}. In the serving container these come from the "
        "endpoint's environment_vars (secret refs for credentials, plaintext for "
        "the Vector Search names). Locally they come from your .env."
    )

# ─── Build the production graph ──────────────────────────────────────────────
# Real LLM (Databricks Model Serving), real Vector Search retriever, and the MCP
# tools loaded once from the bundled stdio server (or a remote server if
# MCP_SERVER_URL is set — Bonus C).
_llm = get_chat_llm()
_retriever = get_retriever(k=4)
# In-process bundled tools (or remote MCP over HTTP if MCP_SERVER_URL is set).
# We avoid the stdio subprocess here — it is the most fragile part of the serving
# container (see DEPLOYMENT_GUIDE §4). The tool CODE is identical either way.
_tools = load_bundled_tools()

graph = build_graph(llm=_llm, retriever=_retriever, tools=_tools)

# Tell MLflow what to serve. The graph is messages-in -> messages-out, so the
# endpoint speaks the OpenAI-compatible chat protocol.
mlflow.models.set_model(graph)
