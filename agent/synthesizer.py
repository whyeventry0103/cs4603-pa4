"""Synthesizer node (Task 1.6).

Combines every step result into one coherent, cited final answer and writes it
to BOTH ``final_answer`` AND the ``messages`` channel as an ``AIMessage``.

Writing to ``messages`` is required for the OpenAI-compatible serving contract:
MLflow serves the graph messages-in -> messages-out and reads the response from
the *last* message. A synthesizer that only sets ``final_answer`` would make the
deployed endpoint return an empty completion (see spec Task 1.6 / DEPLOYMENT_GUIDE §5).
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.prompts import SYNTHESIZER_PROMPT
from agent.state import AnalystState
from agent.utils import last_user_text


def make_synthesizer(llm):
    """Return a synthesizer node bound to ``llm``."""

    def synthesizer(state: AnalystState) -> dict:
        question = last_user_text(state.get("messages", []))
        results = state.get("step_results", [])

        if results:
            joined = "\n".join(results)
            response = llm.invoke(
                [
                    SystemMessage(content=SYNTHESIZER_PROMPT),
                    HumanMessage(
                        content=(
                            f"Original question:\n{question}\n\n"
                            f"Step results:\n{joined}\n\n"
                            "Write the final answer."
                        )
                    ),
                ]
            )
            answer = (getattr(response, "content", "") or "").strip()
        else:
            answer = ""

        if not answer:
            answer = "I could not determine an answer from the available document and tools."

        # Write to BOTH channels — messages is what the endpoint returns.
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    return synthesizer
