"""RAG agent node (Task 1.4) — retrieves from Databricks Vector Search.

For the current plan step this node:
  1. retrieves the top-k chunks from the Vector Search index,
  2. formats them with `[source: file, p.N]` citations,
  3. asks the LLM to extract a single grounded, cited fact (or "not found"),
  4. appends the fact to ``step_results`` and advances the step index.

The retriever is injected (from ``rag/store.py::get_retriever()``) so the local
notebook and the deployed endpoint share one retrieval path, and so the node can
be unit-tested with a fake retriever offline.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import RAG_EXTRACT_PROMPT
from agent.state import AnalystState


def _doc_citation(doc) -> str:
    """Build a '[source: <file>, p.<n>]' tag from a Document's metadata."""
    meta = getattr(doc, "metadata", {}) or {}
    source = meta.get("source") or meta.get("source_uri") or "annual_report.pdf"
    page = meta.get("page")
    if page in (None, ""):
        return f"[source: {source}]"
    # Vector Search returns numeric columns as floats (e.g. 4.0) — show as int.
    try:
        page = int(float(page))
    except (TypeError, ValueError):
        pass
    return f"[source: {source}, p.{page}]"


def format_docs(docs) -> str:
    """Render retrieved documents as citation-tagged excerpts for the LLM.

    The index embeds the context-enriched ``chunk_to_embed`` column, so a managed
    retriever returns that as ``page_content``. For a clean prompt we prefer the
    ``chunk_to_retrieve`` column (also requested in ``rag/store.py``) when it is
    present in the document metadata, falling back to ``page_content`` otherwise.
    """
    if not docs:
        return ""
    blocks = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        text = meta.get("chunk_to_retrieve") or getattr(doc, "page_content", "") or ""
        blocks.append(f"{text.strip()}\n{_doc_citation(doc)}")
    return "\n\n---\n\n".join(blocks)


def _retrieve(retriever, query: str):
    """Call whichever retrieval method the injected object exposes."""
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    if hasattr(retriever, "get_relevant_documents"):
        return retriever.get_relevant_documents(query)
    raise TypeError("retriever must expose .invoke() or .get_relevant_documents()")


def make_rag_agent(retriever, llm):
    """Return a RAG node bound to a retriever and an LLM."""

    def rag_agent(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        idx = state.get("current_step_index", 0)
        step = plan[idx] if idx < len(plan) else ""

        docs = _retrieve(retriever, step)
        context = format_docs(docs)

        if not context:
            fact = "not found in documents"
        else:
            response = llm.invoke(
                [
                    SystemMessage(content=RAG_EXTRACT_PROMPT),
                    HumanMessage(
                        content=f"Retrieval step:\n{step}\n\nRetrieved excerpts:\n{context}"
                    ),
                ]
            )
            fact = (getattr(response, "content", "") or "").strip() or "not found in documents"

        result = f"[Step {idx + 1}] {step}\n-> {fact}"
        return {
            "step_results": state.get("step_results", []) + [result],
            "current_step_index": idx + 1,
        }

    return rag_agent
