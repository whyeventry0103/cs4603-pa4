"""Bonus B — chat-wrapped agent for the `databricks-agents` deploy path.

`agents.deploy()` (Agent Framework) requires the served model's output schema to
be a chat response (`ChatCompletionResponse` / `ChatAgentResponse`), not the raw
LangGraph state that the Part 2 `mlflow.langchain` model returns. So this file
wraps the *same* compiled graph in an `mlflow.pyfunc.ChatAgent`, exposing a clean
messages-in → chat-messages-out contract (this is the PA4 counterpart of the
wk5/16 `agent_chat.py` reference).

Everything else — the graph, the in-process bundled tools, the managed Vector
Search retriever — is identical to Part 2.

Must import cleanly:  python -c "import deployment.agent_model_chat"
"""

from __future__ import annotations

import os

import mlflow
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentMessage, ChatAgentResponse

from agent.graph import build_graph, load_bundled_tools
from config import get_chat_llm
from rag.store import get_retriever

# ─── Fail fast on missing configuration (same contract as agent_model.py) ────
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
        "agent_model_chat.py: missing required environment variables: "
        f"{', '.join(_missing)}."
    )


class DocumentAnalystChatAgent(ChatAgent):
    """Chat wrapper around the Document Analyst graph."""

    def __init__(self) -> None:
        self._graph = build_graph(
            llm=get_chat_llm(),
            retriever=get_retriever(k=4),
            tools=load_bundled_tools(),
        )

    def predict(self, messages, context=None, custom_inputs=None) -> ChatAgentResponse:
        # Convert the incoming ChatAgentMessages into the graph's message dicts.
        graph_input = {"messages": [{"role": m.role, "content": m.content} for m in messages]}
        state = self._graph.invoke(graph_input)

        answer = state.get("final_answer") or ""
        if not answer and state.get("messages"):
            last = state["messages"][-1]
            answer = getattr(last, "content", "") or ""

        return ChatAgentResponse(
            messages=[ChatAgentMessage(role="assistant", content=answer, id="1")]
        )


AGENT = DocumentAnalystChatAgent()
mlflow.models.set_model(AGENT)
