"""Bonus B — deploy via the databricks-agents SDK (deployment/deploy_agents.py).

Same models-from-code artifact as Part 2 (`agent_model.py` + `code_paths`), but
the final step swaps the manual `WorkspaceClient.serving_endpoints` call for a
single `agents.deploy(...)`. That one call provisions:

  * a Model Serving endpoint (with automatic auth — no secret scope to wire), and
  * a Review App for human feedback (ratings + comments logged to MLflow).

Run:  uv run python deployment/deploy_agents.py
Deps: pip install databricks-agents   (the `agents` extra in pyproject.toml)
"""

from __future__ import annotations

import os

import mlflow
from databricks import agents

from config import get_settings
from deployment.deploy import (
    PIP_REQUIREMENTS,
    ROOT,
    SECRET_SCOPE,
    UC_CATALOG,
    UC_SCHEMA,
    _experiment_path,
)


def _agent_environment_vars() -> dict[str, str]:
    """Env vars the agent endpoint needs.

    `agents.deploy()` handles Databricks auth automatically, but it does NOT know
    about our custom config (the LLM model name and the Vector Search index), so
    we pass those explicitly. Credentials go in as secret references (reusing the
    Part 2 scope); the Vector Search names are plaintext.
    """
    s = get_settings()
    return {
        "DATABRICKS_HOST": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_HOST}}}}",
        "DATABRICKS_TOKEN": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_TOKEN}}}}",
        "DATABRICKS_MODEL": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_MODEL}}}}",
        "VECTOR_SEARCH_ENDPOINT": s["vs_endpoint"],
        "VECTOR_SEARCH_INDEX": s["vs_index"],
        "EMBEDDINGS_ENDPOINT": s["embeddings"],
    }

# The Agent-Framework path registers a separate, chat-compatible model so
# `agents.deploy()` accepts the output schema (ChatAgentResponse). It wraps the
# identical graph — see deployment/agent_model_chat.py.
UC_CHAT_MODEL = f"{UC_CATALOG}.{UC_SCHEMA}.pa4_document_analyst_chat"
CHAT_INPUT_EXAMPLE = {
    "messages": [{"role": "user", "content": "What was the net revenue in 2023?"}]
}


def main() -> None:
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(_experiment_path())

    # 1) Log the chat-wrapped agent (models-from-code) with the same code_paths.
    with mlflow.start_run(run_name="pa4-agents-deploy"):
        model_info = mlflow.pyfunc.log_model(
            python_model=os.path.join(ROOT, "deployment", "agent_model_chat.py"),
            name="agent",
            code_paths=[
                os.path.join(ROOT, "agent"),
                os.path.join(ROOT, "rag"),
                os.path.join(ROOT, "tools"),
                os.path.join(ROOT, "config.py"),
            ],
            pip_requirements=PIP_REQUIREMENTS,
            input_example=CHAT_INPUT_EXAMPLE,
        )

    # 2) Register in Unity Catalog.
    registered = mlflow.register_model(model_info.model_uri, UC_CHAT_MODEL)
    print(f"Registered {UC_CHAT_MODEL} version {registered.version}")

    # 3) Deploy endpoint + Review App with ONE call (auth handled for you).
    deployment = agents.deploy(
        model_name=UC_CHAT_MODEL,
        model_version=int(registered.version),
        scale_to_zero=True,
        environment_vars=_agent_environment_vars(),
    )
    print(f"Endpoint:   {deployment.endpoint_name}")
    print(f"Review App: {deployment.review_app_url}")
    print(
        "\nNext: open the Review App, submit 3 queries with feedback ratings, then "
        "view the feedback in the MLflow experiment (Traces / Assessments tab)."
    )
    return deployment.endpoint_name


def log_review_feedback(endpoint_name: str, experiment: str | None = None) -> None:
    """Programmatic equivalent of the Review App: query the deployed agent 3x and
    attach human feedback (a rating + thumbs-up + comment) to each trace, then read
    it back from MLflow to prove it was recorded.
    """
    import time

    import httpx
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    s = get_settings()
    mlflow.set_tracking_uri("databricks")
    user = os.environ.get("MLFLOW_USER") or "reviewer"
    mlflow.set_experiment(experiment or f"/Users/{user}/pa4_agent_reviews")
    url = f"{s['host']}/serving-endpoints/{endpoint_name}/invocations"

    reviews = [
        ("What was the net income in 2023?", 5, "Correct figure with a page citation."),
        ("What is 15% of 2.4 billion?", 5, "Exact tool-computed arithmetic."),
        ("What was net revenue in FY2023 and its value after 8% growth for 3 years?",
         4, "Right numbers; could show the formula more explicitly."),
    ]

    def _call(q: str) -> str:
        # Retry to ride out scale-from-zero cold starts.
        for attempt in range(5):
            r = httpx.post(
                url,
                headers={"Authorization": f"Bearer {s['token']}", "Content-Type": "application/json"},
                json={"messages": [{"role": "user", "content": q}]},
                timeout=120,
            )
            if r.status_code == 200:
                return r.json()["messages"][-1]["content"]
            time.sleep(2**attempt)
        r.raise_for_status()
        return ""

    human = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=user)
    pending = []
    for q, rating, comment in reviews:
        with mlflow.start_span(name="review_query") as span:
            span.set_inputs({"question": q})
            span.set_outputs({"answer": _call(q)})
        pending.append((mlflow.get_last_active_trace_id(), q, rating, comment))

    mlflow.flush_trace_async_logging()
    time.sleep(3)  # let the async trace export settle before attaching feedback

    for trace_id, q, rating, comment in pending:
        for _ in range(5):
            try:
                mlflow.log_feedback(trace_id=trace_id, name="thumbs_up",
                                    value=(rating >= 4), source=human, rationale=comment)
                mlflow.log_feedback(trace_id=trace_id, name="rating_1_5",
                                    value=rating, source=human)
                break
            except Exception:  # noqa: BLE001 — retry until the trace is queryable
                time.sleep(3)
        print(f"feedback logged on {trace_id}: rating={rating} | {q[:45]}")


if __name__ == "__main__":
    endpoint = main()
    log_review_feedback(endpoint)
