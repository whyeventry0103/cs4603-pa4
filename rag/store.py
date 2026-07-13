"""Vector Search retriever factory (Task 1.4 support / rag/store.py).

`get_retriever()` returns a LangChain retriever over the Databricks Vector Search
index built by `ingest.py`. Because the index is a managed Databricks service,
this *exact same* code path runs locally and inside the deployed serving
container — there is no separate embedding path for deployment (spec Task 2.1).

The index uses **managed embeddings** (Delta Sync), so we do not pass an
`Embeddings` object: Databricks embeds the query for us with the model that the
index was created against.
"""

from __future__ import annotations

from config import get_settings

# The index embeds `chunk_to_embed` (context-enriched), but we ask Vector Search to
# also return `chunk_to_retrieve` (the clean text) plus the citation columns, so the
# RAG agent shows the LLM the clean chunk and can build [source: file, p.N] citations.
TEXT_COLUMN = "chunk_to_retrieve"
CITATION_COLUMNS = ["chunk_id", "source", "page"]


def get_vector_store():
    """Return a `DatabricksVectorSearch` handle over the configured index.

    Reads the endpoint/index names from `config.get_settings()`. Raises a clear
    error if they were never configured (so a missing env var fails loudly at
    startup instead of returning empty results).
    """
    from databricks_langchain import DatabricksVectorSearch

    s = get_settings()
    if not s["vs_index"] or not s["vs_endpoint"]:
        raise OSError(
            "VECTOR_SEARCH_INDEX / VECTOR_SEARCH_ENDPOINT are not set. "
            "Configure them in .env (local) or the endpoint environment_vars "
            "(deployed) so the retriever can reach the managed index."
        )

    # NOTE: for a Delta Sync index with **managed embeddings** the text column is
    # already configured on the index, so `text_column`/`embedding` must NOT be
    # passed — we only request the metadata `columns` used for citations.
    return DatabricksVectorSearch(
        endpoint=s["vs_endpoint"],
        index_name=s["vs_index"],
        columns=[TEXT_COLUMN, *CITATION_COLUMNS],
    )


def get_retriever(k: int = 4):
    """Return a top-k retriever over the Vector Search index.

    This is the single factory reused by the RAG agent, the local notebook, and
    the deployed model, guaranteeing identical retrieval everywhere.
    """
    return get_vector_store().as_retriever(search_kwargs={"k": k})
