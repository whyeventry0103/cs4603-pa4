"""Planner node (Task 1.2).

The planner reads the user's question and decomposes it into an ordered list of
2-5 atomic steps (retrieval steps and computation steps). It asks the LLM for a
JSON array and parses it robustly, falling back to a single-step plan (the raw
question) whenever the model returns something unparseable.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import PLANNER_PROMPT
from agent.state import AnalystState
from agent.utils import last_user_text, parse_json_list


def make_planner(llm):
    """Return a planner node bound to ``llm``.

    Injecting the LLM keeps the node testable offline with a fake that returns a
    canned JSON array.
    """

    def planner(state: AnalystState) -> dict:
        question = last_user_text(state.get("messages", []))

        response = llm.invoke(
            [
                SystemMessage(content=PLANNER_PROMPT),
                HumanMessage(content=f"User question:\n{question}"),
            ]
        )
        plan = parse_json_list(getattr(response, "content", "") or "")

        # Graceful fallback: if the model didn't return a usable list, treat the
        # whole question as a single step so the graph still makes progress.
        if not plan:
            plan = [question] if question else ["Answer the user's question."]

        # Cap at 5 steps to match the spec's 2-5 contract and bound the loop.
        plan = plan[:5]

        return {"plan": plan, "current_step_index": 0, "step_results": []}

    return planner
