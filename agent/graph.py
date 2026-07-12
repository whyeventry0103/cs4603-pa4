"""Full Document Analyst graph (Tasks 1.5 + 1.7).

Wires the five nodes into the plan -> supervise -> {retrieve | compute} -> ...
-> synthesize loop, and integrates the GIVEN MCP tool server.

MCP integration supports two transports:
  * **stdio** (Part 1 / Part 2) — the graph launches ``tools/mcp_server.py`` as a
    subprocess. The server code ships inside the serving container via
    ``code_paths``.
  * **streamable-http** (Bonus C) — when ``MCP_SERVER_URL`` is configured the
    graph connects to a *remote* MCP service over HTTP with a bearer token.

All external dependencies (LLM, retriever, tools) are injected so the graph can
be compiled and unit-tested offline with fakes (see ``tests/test_smoke.py``).
"""

from __future__ import annotations

import os
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.planner import make_planner
from agent.prompts import MCP_STEP_PROMPT
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH, make_supervisor, route_from_supervisor
from agent.synthesizer import make_synthesizer
from agent.utils import run_coro_sync


def _tool_text(result) -> str:
    """Normalise an MCP tool result into a plain string.

    MCP tools return a list of content blocks like
    ``[{"type": "text", "text": "16.91 * 1.10 = 18.601"}]``; older/other tools
    may return a bare string. Extract the text either way.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in result
        ]
        return " ".join(p for p in parts if p).strip() or str(result)
    return str(result)


def _default_server_path() -> str:
    """Absolute path to the GIVEN stdio MCP server (`tools/mcp_server.py`).

    Resolved via the importable ``tools`` package first, so it works no matter
    how MLflow lays out ``code_paths`` inside the serving container; falls back
    to a path relative to this file for a plain local checkout.
    """
    try:
        import tools

        return os.path.join(os.path.dirname(os.path.abspath(tools.__file__)), "mcp_server.py")
    except Exception:  # noqa: BLE001 — fall back to the repo-relative path
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "tools", "mcp_server.py")


def load_mcp_tools(
    server_path: str | None = None,
    mcp_url: str | None = None,
    token: str | None = None,
):
    """Connect to the MCP server and return its tools as LangChain tools.

    * ``mcp_url`` set (Bonus C) -> connect over streamable HTTP with a bearer token.
    * otherwise -> spawn ``server_path`` (or the default) over stdio.

    Tools are loaded once here (at graph-build time) and their connection is
    captured inside each tool, so later invocations are self-contained.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    # Environment fallbacks so the deployed model can be pointed at a remote
    # server purely via env vars (spec Bonus C step 4).
    mcp_url = mcp_url or os.environ.get("MCP_SERVER_URL") or None
    token = token or os.environ.get("DATABRICKS_TOKEN", "")

    if mcp_url:
        connection = {
            "url": f"{mcp_url.rstrip('/')}/mcp",
            "transport": "streamable_http",
            "headers": {"Authorization": f"Bearer {token}"} if token else {},
        }
    else:
        connection = {
            "command": sys.executable,
            "args": [server_path or _default_server_path()],
            "transport": "stdio",
        }

    client = MultiServerMCPClient({"analyst": connection})
    return run_coro_sync(client.get_tools())


def load_tools_in_process():
    """Bind the GIVEN tool functions directly as LangChain tools (no subprocess).

    ``@mcp.tool()`` leaves the underlying functions as plain callables, so we can
    wrap them as ``StructuredTool``s and run them in-process. This is the robust
    path for the **serving container**: identical bundled tool code, but without
    the fragile stdio subprocess / event-loop handling the deployment guide warns
    about. Local runs and the notebook still use real MCP over stdio.
    """
    from langchain_core.tools import StructuredTool

    import tools.mcp_server as m

    fns = [m.calculate, m.percentage_change, m.growth_rate, m.compare_values, m.unit_convert]
    return [StructuredTool.from_function(fn) for fn in fns]


def load_bundled_tools(server_path: str | None = None, mcp_url: str | None = None, token: str | None = None):
    """Load tools for a bundled deployment, preferring robustness.

    * ``MCP_SERVER_URL`` set (Bonus C) -> remote MCP over HTTP.
    * otherwise -> in-process tools (no subprocess), which is what the serving
      container should use.
    """
    if mcp_url or os.environ.get("MCP_SERVER_URL"):
        return load_mcp_tools(mcp_url=mcp_url, token=token)
    return load_tools_in_process()


def make_mcp_node(tools, llm):
    """Return a computation node that executes one plan step via the MCP tools.

    The node binds the tools to the LLM, lets the model choose exactly one tool
    call for the current step (using earlier step results for the numbers), runs
    the tool synchronously, and appends the deterministic result.
    """
    llm_with_tools = llm.bind_tools(tools) if hasattr(llm, "bind_tools") else llm
    tools_by_name = {t.name: t for t in tools}

    def _run_tool(name: str, args: dict) -> str:
        tool = tools_by_name.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'"
        try:
            result = run_coro_sync(tool.ainvoke(args))
        except Exception as exc:  # noqa: BLE001 — surface tool errors as text
            return f"Error running tool '{name}': {exc}"
        return _tool_text(result)

    def mcp_tools(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        idx = state.get("current_step_index", 0)
        step = plan[idx] if idx < len(plan) else ""
        prior = "\n".join(state.get("step_results", [])) or "(none yet)"

        response = llm_with_tools.invoke(
            [
                SystemMessage(content=MCP_STEP_PROMPT),
                HumanMessage(
                    content=(
                        f"Computation step:\n{step}\n\n"
                        f"Results of earlier steps (use these for the numbers):\n{prior}"
                    )
                ),
            ]
        )

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            outputs = [
                _run_tool(tc["name"], tc.get("args", {}) or {}) for tc in tool_calls
            ]
            computed = "; ".join(outputs)
        else:
            # Fallback: no tool call — record the model's text so the loop still
            # advances (and the synthesizer can note the gap).
            computed = (getattr(response, "content", "") or "").strip() or (
                "not computed (no tool call produced)"
            )

        result = f"[Step {idx + 1}] {step}\n-> {computed}"
        return {
            "step_results": state.get("step_results", []) + [result],
            "current_step_index": idx + 1,
        }

    return mcp_tools


def build_graph(llm=None, retriever=None, tools=None, mcp_url=None):
    """Assemble and compile the full Document Analyst graph.

    Any dependency left as ``None`` is created from the environment via the
    shared factories, so ``build_graph()`` "just works" in production while the
    smoke test can inject fakes for a fully offline run.
    """
    if llm is None:
        from config import get_chat_llm

        llm = get_chat_llm()
    if retriever is None:
        from rag.store import get_retriever

        retriever = get_retriever()
    if tools is None:
        tools = load_mcp_tools(mcp_url=mcp_url)

    builder = StateGraph(AnalystState)
    builder.add_node("planner", make_planner(llm))
    builder.add_node("supervisor", make_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(MCP, make_mcp_node(tools, llm))
    builder.add_node(SYNTH, make_synthesizer(llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {RAG: RAG, MCP: MCP, SYNTH: SYNTH},
    )
    builder.add_edge(RAG, "supervisor")
    builder.add_edge(MCP, "supervisor")
    builder.add_edge(SYNTH, END)

    return builder.compile()
