"""State schema for the Document Analyst graph (Task 1.1).

`AnalystState` is the single typed channel that flows through every node. The
`messages` channel uses the `add_messages` reducer so it accumulates across nodes
(and is the entry/exit channel the deployed OpenAI-compatible endpoint reads).
Every other field is internal scratch space overwritten by the node that owns it.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AnalystState(TypedDict):
    """Typed state shared by all Document Analyst nodes.

    Fields
    ------
    messages:
        Conversation history. Uses the ``add_messages`` reducer, so each node's
        returned messages are appended rather than replacing the channel. The
        user query arrives here and the final ``AIMessage`` leaves here.
    plan:
        Ordered list of atomic steps produced by the planner.
    current_step_index:
        Index into ``plan`` of the step currently being executed.
    step_results:
        Results (facts / computations) collected from completed steps, in order.
    next_agent:
        Routing decision written by the supervisor: ``"rag_agent"``,
        ``"mcp_tools"`` or ``"synthesizer"``.
    final_answer:
        The synthesized natural-language answer (also mirrored onto ``messages``).
    """

    messages: Annotated[list, add_messages]
    plan: list[str]
    current_step_index: int
    step_results: list[str]
    next_agent: str
    final_answer: str
