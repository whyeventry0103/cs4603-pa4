"""Log, register, and serve the Document Analyst (Tasks 2.2 + 2.3).

Run:  uv run python deployment/deploy.py

Pipeline (the same three calls you ran in wk5/15, plus PA4's code_paths):

    log_model  ──▶ MLflow (models-from-code, ships agent/ rag/ tools/ config.py)
    register_model ─▶ Unity Catalog ($UC_CATALOG.$UC_SCHEMA.$MODEL_NAME)
    serving_endpoints.create/update ─▶ Model Serving endpoint (Small, scale-to-zero)

Credentials reach the container as **secret references**; the non-secret Vector
Search names are passed as plaintext so the retriever can find the index.
"""

from __future__ import annotations

import os

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
)

from config import get_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─── Names (env-driven) ──────────────────────────────────────────────────────
UC_CATALOG = os.environ.get("UC_CATALOG", "cs4603")
UC_SCHEMA = os.environ.get("UC_SCHEMA", "default")
MODEL_NAME = os.environ.get("MODEL_NAME", "pa4_document_analyst")
UC_MODEL = f"{UC_CATALOG}.{UC_SCHEMA}.{MODEL_NAME}"
ENDPOINT_NAME = os.environ.get("SERVING_ENDPOINT_NAME", "pa4-document-analyst")
SECRET_SCOPE = os.environ.get("SECRET_SCOPE", "cs4603-deploy")

PIP_REQUIREMENTS = [
    "mlflow>=2.16.0",
    "langgraph>=0.2.0",
    "langchain>=0.3.0",
    "langchain-core>=0.3.0",
    "langchain-openai>=0.2.0",
    "databricks-langchain>=0.1.0",
    "databricks-vectorsearch>=0.40",
    "databricks-sdk>=0.23.0",
    "langchain-mcp-adapters>=0.0.5",
    "mcp>=1.0.0",
    "openai>=1.40.0",
    "httpx>=0.27.0",
    "python-dotenv>=1.0.0",
]

INPUT_EXAMPLE = {
    "messages": [{"role": "user", "content": "What was the net revenue in 2023?"}]
}


def _experiment_path() -> str:
    """A per-user MLflow experiment path in the workspace."""
    user = WorkspaceClient().current_user.me().user_name
    return f"/Users/{user}/{MODEL_NAME}"


def log_and_register():
    """Log the models-from-code model and register a Unity Catalog version."""
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(_experiment_path())

    with mlflow.start_run(run_name="pa4-document-analyst"):
        model_info = mlflow.langchain.log_model(
            lc_model=os.path.join(ROOT, "deployment", "agent_model.py"),
            name="agent",  # newer MLflow uses name= (older used artifact_path=)
            code_paths=[  # ship local packages so the container can import them
                os.path.join(ROOT, "agent"),
                os.path.join(ROOT, "rag"),
                os.path.join(ROOT, "tools"),
                os.path.join(ROOT, "config.py"),
            ],
            pip_requirements=PIP_REQUIREMENTS,
            input_example=INPUT_EXAMPLE,
        )

    registered = mlflow.register_model(model_info.model_uri, UC_MODEL)
    print(f"Registered {UC_MODEL} version {registered.version}")
    return UC_MODEL, registered.version


def ensure_secrets() -> None:
    """Create the secret scope and store the credentials the endpoint needs.

    The serving container has no .env, so the three credentials are stored once
    in a secret scope and injected by reference (never plaintext).
    """
    w = WorkspaceClient()
    s = get_settings()

    scopes = {sc.name for sc in (w.secrets.list_scopes() or [])}
    if SECRET_SCOPE not in scopes:
        w.secrets.create_scope(scope=SECRET_SCOPE)
        print(f"Created secret scope {SECRET_SCOPE}")

    w.secrets.put_secret(scope=SECRET_SCOPE, key="DATABRICKS_HOST", string_value=s["host"])
    w.secrets.put_secret(scope=SECRET_SCOPE, key="DATABRICKS_TOKEN", string_value=s["token"])
    w.secrets.put_secret(scope=SECRET_SCOPE, key="DATABRICKS_MODEL", string_value=s["model"])
    print(f"Stored DATABRICKS_HOST/TOKEN/MODEL in scope {SECRET_SCOPE}")


def _served_entity(version: str) -> ServedEntityInput:
    s = get_settings()
    return ServedEntityInput(
        entity_name=UC_MODEL,
        entity_version=version,
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars={
            # Credentials — secret references (never plaintext).
            "DATABRICKS_HOST": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_HOST}}}}",
            "DATABRICKS_TOKEN": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_TOKEN}}}}",
            "DATABRICKS_MODEL": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_MODEL}}}}",
            # Not secrets — the retriever needs these to reach the VS index.
            "VECTOR_SEARCH_ENDPOINT": s["vs_endpoint"],
            "VECTOR_SEARCH_INDEX": s["vs_index"],
            "EMBEDDINGS_ENDPOINT": s["embeddings"],
        },
    )


def create_or_update_endpoint(uc_name: str, version: str) -> str:
    """Create the serving endpoint (or roll it to a new version) and wait READY."""
    w = WorkspaceClient()
    config = EndpointCoreConfigInput(
        name=ENDPOINT_NAME,
        served_entities=[_served_entity(version)],
    )

    existing = {e.name for e in w.serving_endpoints.list()}
    if ENDPOINT_NAME in existing:
        print(f"Updating endpoint {ENDPOINT_NAME} -> version {version} ...")
        w.serving_endpoints.update_config_and_wait(
            name=ENDPOINT_NAME, served_entities=config.served_entities
        )
    else:
        print(f"Creating endpoint {ENDPOINT_NAME} (version {version}) ...")
        w.serving_endpoints.create_and_wait(name=ENDPOINT_NAME, config=config)

    url = f"{get_settings()['host']}/serving-endpoints/{ENDPOINT_NAME}/invocations"
    print(f"Endpoint READY: {url}")
    return url


if __name__ == "__main__":
    ensure_secrets()
    name, ver = log_and_register()
    create_or_update_endpoint(name, ver)
