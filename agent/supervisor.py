"""Supervisor node + routing edge (Task 1.3).

The supervisor looks at the *current* plan step and decides which specialist
executes it. When every step has been executed it routes to the synthesizer.
Routing uses a constrained one-word LLM classification with a keyword-based
fallback, so a noisy model response still resolves to a valid node.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import SUPERVISOR_PROMPT
from agent.state import AnalystState

RAG = "rag_agent"
MCP = "mcp_tools"
SYNTH = "synthesizer"

# Words that strongly imply a computation step, used as a deterministic fallback
# when the LLM classification is ambiguous.
_CALC_HINTS = (
    "calculat", "compute", "growth", "cagr", "percent", "%", "ratio", "multiply",
    "divide", "sum", "difference", "compare", "convert", "project", "increase by",
    "decrease by", "average", "times", "product of",
)


def _looks_like_calculation(step: str) -> bool:
    s = step.lower()
    return any(h in s for h in _CALC_HINTS)


def make_supervisor(llm):
    """Return a supervisor node bound to ``llm``."""

    def supervisor(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        idx = state.get("current_step_index", 0)

        # All steps done -> synthesize the final answer.
        if idx >= len(plan):
            return {"next_agent": SYNTH}

        step = plan[idx]
        response = llm.invoke(
            [
                SystemMessage(content=SUPERVISOR_PROMPT),
                HumanMessage(content=f"Step to route:\n{step}"),
            ]
        )
        decision = (getattr(response, "content", "") or "").strip().lower()

        if MCP in decision or "mcp" in decision or "tool" in decision:
            next_agent = MCP
        elif RAG in decision or "rag" in decision or "retriev" in decision:
            next_agent = RAG
        else:
            # Ambiguous model output — fall back to a keyword heuristic.
            next_agent = MCP if _looks_like_calculation(step) else RAG

        return {"next_agent": next_agent}

    return supervisor


def route_from_supervisor(state: AnalystState) -> str:
    """Conditional-edge function: map the supervisor decision to a node name."""
    return state.get("next_agent", SYNTH)
