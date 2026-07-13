"""Corpus ingestion into Databricks Vector Search (Task 0.3 / rag/ingest.py).

Mirrors the PA2 Part 1 pipeline, adapted to the Meridian annual report:

    PDF in a UC Volume
      --ai_parse_document-->  parsed variant (document.elements / pages)
      --ai_prep_search----->  chunks (chunk_id, chunk_to_retrieve, chunk_to_embed)
      --explode------------>  Delta table (+ source, page) with Change Data Feed
      --Delta Sync index---> managed-embedding Vector Search index (TRIGGERED)

`build_chunks_table` is designed to run **inside a Databricks notebook** (it needs
a Spark session with the `ai_parse_document` / `ai_prep_search` SQL functions).
`create_index` and `sync_index` use the Vector Search SDK and work from anywhere
with `DATABRICKS_HOST` / `DATABRICKS_TOKEN`.

The exact table/index names are read from the environment (see `.env`), so the
retriever in `rag/store.py` and the deployed model resolve the same index.
"""

from __future__ import annotations

import os

from config import get_settings

# ─── Names (env-driven, with sensible PA4 defaults) ──────────────────────────
CHUNKS_TABLE = os.environ.get("SOURCE_TABLE", "cs4603.default.pa4_analyst_chunks")
VOLUME_DIR = os.environ.get("UC_VOLUME", "/Volumes/cs4603/default/pa4")
PDF_PATH = f"{VOLUME_DIR}/annual_report.pdf"


def build_chunks_table(
    spark,
    volume_path: str = PDF_PATH,
    chunks_table: str = CHUNKS_TABLE,
) -> None:
    """Parse + chunk the PDF into a Delta table (run in a Databricks notebook).

    Produces the columns the Delta Sync index needs — ``chunk_id``,
    ``chunk_to_retrieve``, ``chunk_to_embed`` — plus ``source`` and ``page``
    metadata for citations. Change Data Feed is enabled so a TRIGGERED index can
    sync incrementally.

    Parameters
    ----------
    spark:
        The active ``SparkSession`` (``spark`` in a Databricks notebook).
    volume_path:
        Path to the PDF in a Unity Catalog Volume.
    chunks_table:
        Fully-qualified target Delta table name.
    """
    spark.sql(
        f"""
        CREATE OR REPLACE TABLE {chunks_table}
        TBLPROPERTIES (delta.enableChangeDataFeed = true) AS
        WITH parsed AS (
          SELECT ai_parse_document(content) AS doc
          FROM READ_FILES('{volume_path}', format => 'binaryFile')
        ),
        chunked AS (
          SELECT ai_prep_search(doc) AS prepped FROM parsed
        ),
        exploded AS (
          SELECT explode(cast(prepped:document:contents AS ARRAY<VARIANT>)) AS c
          FROM chunked
        )
        SELECT
          cast(c:chunk_id           AS STRING) AS chunk_id,
          cast(c:chunk_to_retrieve  AS STRING) AS chunk_to_retrieve,
          cast(c:chunk_to_embed     AS STRING) AS chunk_to_embed,
          'annual_report.pdf'                  AS source,
          cast(c:pages[0]:page_id   AS BIGINT) + 1 AS page   -- 0-indexed -> human page
        FROM exploded
        """
    )
    n = spark.table(chunks_table).count()
    print(f"Wrote {n} chunks to {chunks_table}")


def create_index() -> None:
    """Create a STANDARD endpoint (if needed) and a TRIGGERED Delta Sync index.

    Uses managed embeddings: Databricks embeds ``chunk_to_embed`` with
    ``$EMBEDDINGS_ENDPOINT`` at sync time, so no embedding code ships with the
    model. We embed ``chunk_to_embed`` (the context-enriched text that
    ``ai_prep_search`` produces for exactly this purpose: it prepends document
    context such as the company name and fiscal year, which improves retrieval),
    while ``chunk_to_retrieve`` remains the clean text handed back to the LLM.
    Idempotent, safe to re-run.
    """
    from databricks.vector_search.client import VectorSearchClient

    s = get_settings()
    endpoint = s["vs_endpoint"]
    index_name = s["vs_index"]
    embeddings = s["embeddings"]

    vsc = VectorSearchClient(disable_notice=True)

    # 1) Ensure the (STANDARD) endpoint exists.
    existing = {e["name"] for e in vsc.list_endpoints().get("endpoints", [])}
    if endpoint not in existing:
        vsc.create_endpoint(name=endpoint, endpoint_type="STANDARD")
        vsc.wait_for_endpoint(name=endpoint, verbose=True)

    # 2) Create the Delta Sync index with managed embeddings.
    vsc.create_delta_sync_index(
        endpoint_name=endpoint,
        index_name=index_name,
        source_table_name=CHUNKS_TABLE,
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="chunk_to_embed",  # the context-enriched text (see docstring)
        embedding_model_endpoint_name=embeddings,
    )
    print(f"Created index {index_name} on endpoint {endpoint}")


def sync_index() -> None:
    """Trigger a sync of the (TRIGGERED) index and wait until it is ready."""
    from databricks.vector_search.client import VectorSearchClient

    s = get_settings()
    vsc = VectorSearchClient(disable_notice=True)
    index = vsc.get_index(endpoint_name=s["vs_endpoint"], index_name=s["vs_index"])
    index.sync()
    print(f"Sync triggered for {s['vs_index']}")
