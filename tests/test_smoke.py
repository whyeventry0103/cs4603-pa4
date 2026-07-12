"""Offline smoke test for the Document Analyst graph (Bonus A test target).

Proves the graph wires up and executes end-to-end WITHOUT Databricks or the
network: we inject a fake LLM, a fake retriever, and a fake MCP tool. This is the
target the Bonus A CI pipeline runs before any deploy.

Run:  uv run pytest -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from agent.graph import build_graph  # noqa: E402


# ─── Fakes (no network) ──────────────────────────────────────────────────────
class FakeLLM:
    """Prompt-routing fake: returns canned output based on the system prompt."""

    def __init__(self):
        self._tools = []

    def bind_tools(self, tools):
        self._tools = tools
        return self

    def invoke(self, messages):
        system = messages[0].content if messages else ""
        human = messages[-1].content if messages else ""

        if "planning module" in system:
            return AIMessage(
                content='["Find Meridian net revenue for FY2023", '
                '"Apply 10% growth to that revenue"]'
            )
        if "routing supervisor" in system:
            step = human.lower()
            decision = "mcp_tools" if ("growth" in step or "apply" in step) else "rag_agent"
            return AIMessage(content=decision)
        if "retrieval specialist" in system:
            return AIMessage(
                content="Meridian's net revenue in FY2023 was ¥16.91 trillion "
                "[source: annual_report.pdf, p.4]"
            )
        if "calculation specialist" in system:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate",
                        "args": {"expression": "16.91 * 1.10"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        if "synthesis module" in system:
            return AIMessage(
                content="Meridian's FY2023 net revenue was ¥16.91 trillion "
                "[source: annual_report.pdf, p.4]; a 10% increase would be "
                "≈ ¥18.60 trillion (16.91 × 1.10)."
            )
        return AIMessage(content="")


class FakeRetriever:
    def invoke(self, query):
        return [
            Document(
                page_content="In FY2023, net revenue was ¥16.91 trillion.",
                metadata={"source": "annual_report.pdf", "page": 4},
            )
        ]


class FakeTool:
    name = "calculate"

    async def ainvoke(self, args):
        # Mimic the real MCP tool's string output.
        return "16.91 * 1.10 = 18.601"


def test_graph_module_imports():
    """Minimal collection guard: the graph module must import cleanly."""
    from agent.graph import build_graph  # noqa: F401


def test_graph_executes_combined_query():
    """A combined retrieval+calculation query runs both specialists and answers."""
    graph = build_graph(llm=FakeLLM(), retriever=FakeRetriever(), tools=[FakeTool()])

    result = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What was FY2023 net revenue and its value after 10% growth?",
                }
            ]
        }
    )

    # A plan was produced (2 steps).
    assert len(result["plan"]) == 2
    # Both specialists ran -> two step results, one cited, one computed.
    assert len(result["step_results"]) == 2
    assert any("16.91" in r for r in result["step_results"])
    assert any("18.6" in r for r in result["step_results"])
    # The final answer surfaced on messages[-1] (the serving contract).
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["final_answer"]
    assert result["messages"][-1].content == result["final_answer"]


def test_retrieval_only_query():
    """A single-lookup plan routes only to the RAG agent."""

    class SingleStepLLM(FakeLLM):
        def invoke(self, messages):
            system = messages[0].content if messages else ""
            if "planning module" in system:
                return AIMessage(content='["Find Meridian net income for FY2023"]')
            return super().invoke(messages)

    graph = build_graph(
        llm=SingleStepLLM(), retriever=FakeRetriever(), tools=[FakeTool()]
    )
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "What was net income in 2023?"}]}
    )
    assert len(result["plan"]) == 1
    assert len(result["step_results"]) == 1
    assert result["messages"][-1].content == result["final_answer"]
