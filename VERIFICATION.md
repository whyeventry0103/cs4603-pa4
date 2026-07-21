# PA4 Verification Walkthrough

A hands-on checklist to prove, with your own eyes, that every part of PA4 is
actually built and deployed. Run each command and compare against the "Expect"
block, or follow the "In the UI" path in a browser. Nothing here needs the
`databricks` CLI (you do not have it installed); everything uses `curl`, the
project's Python venv, the Databricks web console, and `gh`.

Work from the project root:

```bash
cd /Users/apple/cs4603-pa4
```

---

## Step 0. Set up the environment and load your credentials

First make sure all dependencies (including `ruff` and `pytest`) are installed:

```bash
uv sync --all-extras
```

Every `curl` command below reads `$DATABRICKS_HOST` and `$DATABRICKS_TOKEN`. Load
them once from your `.env` (this keeps the token out of your command history and
out of this document):

```bash
set -a; source .env; set +a
echo "Host: $DATABRICKS_HOST"
```

**Expect:** `Host: https://dbc-6b03baa7-e4f7.cloud.databricks.com`

The Python checks use the project venv directly: `.venv/bin/python`.

**Databricks console:** open `$DATABRICKS_HOST` in a browser and sign in. The UI
paths below are relative to that.

### Quick tick-list

- [ ] 0.2 MCP server exposes 5 tools
- [ ] 0.3 Vector Search index READY, embeds `chunk_to_embed`, 7 rows
- [ ] 1.x Graph answers retrieval, computation, and combined queries locally
- [ ] 2.2 Model registered in Unity Catalog
- [ ] 2.3 Secret scope `cs4603-deploy` has the 3 secrets
- [ ] 2.3 Serving endpoint READY, Small, scale-to-zero, secret refs + VS env vars
- [ ] 2.4 Endpoint answers over curl and the OpenAI SDK
- [ ] 3.x Client SDK: health check, ask, streaming, timeout, retry
- [ ] A GitHub Actions: deploy on main, skipped on branches, manual trigger
- [ ] B `agents.deploy()` endpoint READY + Review App + feedback in MLflow
- [ ] C Databricks App running with an HTTPS URL + remote MCP over HTTP

---

## Part 0.2. The MCP tool server

**What you are checking:** the five math tools load over stdio.

```bash
.venv/bin/python - <<'PY'
import sys, asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
async def main():
    c = MultiServerMCPClient({"analyst": {"command": sys.executable,
        "args": ["tools/mcp_server.py"], "transport": "stdio"}})
    tools = await c.get_tools()
    print("tools:", sorted(t.name for t in tools))
    calc = next(t for t in tools if t.name == "calculate")
    print("calculate:", await calc.ainvoke({"expression": "16.91 * (1.08 ** 3)"}))
asyncio.run(main())
PY
```

**Expect:**

```
tools: ['calculate', 'compare_values', 'growth_rate', 'percentage_change', 'unit_convert']
calculate: [{'type': 'text', 'text': '16.91 * (1.08 ** 3) = 21.3017', ...}]
```

---

## Part 0.3. The Vector Search index

**What you are checking:** the Delta Sync index exists, is READY, embeds the
context-enriched `chunk_to_embed` column with managed embeddings, and has rows.

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.0/vector-search/indexes/cs4603.default.pa4_analyst_index" \
| python3 -c "import sys,json;d=json.load(sys.stdin);s=d['delta_sync_index_spec'];print('primary_key:',d['primary_key']);print('embedding_source:',s['embedding_source_columns'][0]['name'],'via',s['embedding_source_columns'][0]['embedding_model_endpoint_name']);print('pipeline_type:',s['pipeline_type']);print('ready:',d['status']['ready'],'| rows:',d['status']['indexed_row_count'])"
```

**Expect:**

```
primary_key: chunk_id
embedding_source: chunk_to_embed via databricks-gte-large-en
pipeline_type: TRIGGERED
ready: True | rows: 7
```

**Prove retrieval actually returns cited chunks** (this uses the same
`rag/store.py` retriever the agent uses):

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
from rag.store import get_retriever
for d in get_retriever(k=3).invoke("What was net revenue in fiscal year 2023?"):
    clean = d.metadata.get("chunk_to_retrieve") or d.page_content
    print(f"[p.{int(float(d.metadata.get('page',0)))}] {d.metadata.get('source')}: {clean[:70].strip()!r}")
PY
```

**Expect:** three lines, each `[p.N] annual_report.pdf: '...'` with real report text.

**In the UI:** Catalog icon in the left nav, then `cs4603` > `default` >
`pa4_analyst_index`. The overview shows status ONLINE, the source table
`pa4_analyst_chunks`, and the embedding column. You can also open the
`pa4_analyst_chunks` table and see the `chunk_id / chunk_to_retrieve /
chunk_to_embed / source / page` columns.

---

## Part 1. The multi-agent graph (local)

**What you are checking:** the graph answers all three query shapes locally, using
the live LLM, the live index, and the MCP tools.

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
from config import get_chat_llm
from agent.graph import build_graph, load_mcp_tools
from rag.store import get_retriever
g = build_graph(llm=get_chat_llm(), retriever=get_retriever(k=4), tools=load_mcp_tools())
for q in ["What was the net income in 2023?",
          "What is 15% of 2.4 billion?",
          "What was net revenue in FY2023, and its value after 8% growth for 3 years?"]:
    r = g.invoke({"messages": [{"role": "user", "content": q}]})
    print("Q:", q)
    print("  plan:", r["plan"])
    print("  answer:", r["messages"][-1].content, "\n")
PY
```

**Expect:** the retrieval query answers with a `[source: annual_report.pdf, p.N]`
citation, the computation query answers about 360 million, and the combined query
resolves to about 21.30 trillion yen (16.91 times 1.08 cubed) with a citation. The
plan for the combined query has two steps.

> The full runnable version of this, with the graph diagram and a step-by-step
> execution trace, is in `pa4.ipynb` (all outputs are saved).

---

## Part 2.2. The registered model in Unity Catalog

**What you are checking:** the model is registered with one or more versions.

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.1/unity-catalog/models/cs4603.default.pa4_document_analyst/versions" \
| python3 -c "import sys,json;print('versions:',[v['version'] for v in json.load(sys.stdin).get('model_versions',[])])"
```

**Expect:** a list of versions, for example `versions: [7, 6, 5, 4, 3, 2, 1]`
(the number grows every time the CI pipeline deploys; the endpoint serves the
latest).

**In the UI:** Catalog > `cs4603` > `default` > Models > `pa4_document_analyst`.
You will see the version list and their timestamps.

---

## Part 2.3. The secret scope

**What you are checking:** the scope exists and holds the three credentials (you
can list the keys but never read the values back, which is the point of a secret
store).

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.0/secrets/scopes/list" \
| python3 -c "import sys,json;print('scopes:',[s['name'] for s in json.load(sys.stdin).get('scopes',[])])"

curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.0/secrets/list?scope=cs4603-deploy" \
| python3 -c "import sys,json;print('keys:',[s['key'] for s in json.load(sys.stdin).get('secrets',[])])"
```

**Expect:**

```
scopes: ['cs4603-deploy']
keys: ['DATABRICKS_HOST', 'DATABRICKS_MODEL', 'DATABRICKS_TOKEN']
```

---

## Part 2.3. The serving endpoint

**What you are checking:** the endpoint is READY, sized Small with scale-to-zero,
and injects the credentials as secret references (never plaintext) plus the Vector
Search names as plaintext.

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.0/serving-endpoints/pa4-document-analyst" \
| python3 -c "
import sys,json;d=json.load(sys.stdin)
print('state:',d['state'])
se=d['config']['served_entities'][0]
print('serving:',se['entity_name'],'v'+str(se['entity_version']),'| workload:',se['workload_size'],'| scale_to_zero:',se['scale_to_zero_enabled'])
for k,v in (se.get('environment_vars') or {}).items(): print('   ',k,'=',v)
"
```

**Expect:**

```
state: {'ready': 'READY', 'config_update': 'NOT_UPDATING', ...}
serving: cs4603.default.pa4_document_analyst v7 | workload: Small | scale_to_zero: True
    DATABRICKS_HOST = {{secrets/cs4603-deploy/DATABRICKS_HOST}}
    DATABRICKS_MODEL = {{secrets/cs4603-deploy/DATABRICKS_MODEL}}
    DATABRICKS_TOKEN = {{secrets/cs4603-deploy/DATABRICKS_TOKEN}}
    EMBEDDINGS_ENDPOINT = databricks-gte-large-en
    VECTOR_SEARCH_ENDPOINT = cs4603_rag_endpoint
    VECTOR_SEARCH_INDEX = cs4603.default.pa4_analyst_index
```

Notice the three credentials are `{{secrets/...}}` references, not real values.
That is the Task 2.3 requirement, verified.

**In the UI:** left nav Serving > `pa4-document-analyst`. The detail page shows
state Ready, the served model version, and under Edit you can see the environment
variables and the secret references. The Logs tab shows the container output.

---

## Part 2.4. Call the deployed endpoint

**Raw `curl`** (shows the messages-out state the endpoint returns):

```bash
curl -s -X POST "$DATABRICKS_HOST/serving-endpoints/pa4-document-analyst/invocations" \
  -H "Authorization: Bearer $DATABRICKS_TOKEN" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What was the net income in 2023?"}]}' \
| python3 -c "import sys,json;print('answer:',json.load(sys.stdin)[0]['messages'][-1]['content'])"
```

**Expect:** `answer: The company's net income for fiscal year 2023 was ¥1,107 billion [source: annual_report.pdf, p.4].`

**OpenAI SDK** (reads the raw body, since a models-from-code graph returns state,
not `choices`):

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
import openai, os, json
c = openai.OpenAI(api_key=os.environ["DATABRICKS_TOKEN"],
                  base_url=f"{os.environ['DATABRICKS_HOST']}/serving-endpoints")
raw = c.chat.completions.with_raw_response.create(
    model="pa4-document-analyst",
    messages=[{"role": "user", "content": "What was operating profit in FY2023?"}])
print(json.loads(raw.text)[0]["messages"][-1]["content"])
PY
```

**Expect:** an answer citing the report (operating profit was ¥1,124 billion, p.5).

---

## Part 3. The Python client SDK

**What you are checking:** health check, a simple ask, streaming (with the
documented single-chunk fallback), the timeout path, and the retry/backoff path.

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
import time, httpx
from client.sdk import DocumentAnalystClient, AnalystClientError

c = DocumentAnalystClient("pa4-document-analyst")   # reads host/token from env
print("health_check():", c.health_check())
print("ask():", c.ask("What was the net income in 2023?"))
print("streaming:", list(c.ask_streaming("Summarize FY2023 revenue and net income."))[:1])

# timeout
try:
    DocumentAnalystClient("pa4-document-analyst", timeout=0.001, max_retries=1).ask("x")
except TimeoutError as e:
    print("timeout handled:", str(e)[:60])

# retry/backoff on injected 503s
calls = {"n": 0}; orig = httpx.post
def flaky(*a, **k):
    calls["n"] += 1
    return httpx.Response(503, json={"message": "scaling"}, request=httpx.Request("POST", "http://x"))
httpx.post = flaky
try:
    t = time.monotonic(); DocumentAnalystClient("pa4-document-analyst", max_retries=3).ask("x")
except AnalystClientError as e:
    print(f"retry handled: {calls['n']} attempts, ~{time.monotonic()-t:.0f}s backoff")
finally:
    httpx.post = orig
PY
```

**Expect:** `health_check(): True`, a cited answer from `ask()`, one streamed chunk
containing the full answer, a handled `TimeoutError`, and `retry handled: 4
attempts, ~7s backoff`.

You can also run the offline unit tests, which exercise the SDK against mocked HTTP:

```bash
.venv/bin/python -m pytest tests/test_client.py -q
```

**Expect:** all tests pass.

---

## Bonus A. GitHub Actions CI/CD

**What you are checking:** the pipeline runs on real runners, deploys on `main`,
skips deploy on feature branches, and supports a manual trigger.

```bash
gh run list -R whyeventry0103/cs4603-pa4 -L 6 \
  --json headBranch,event,conclusion \
  -q '.[] | "\(.headBranch) | \(.event) | \(.conclusion)"'
```

**Expect:** rows like `main | push | success` and `test-ci | push | success` and
`test-ci | workflow_dispatch | success`.

**Prove the deploy job runs on main but is skipped on a branch:**

```bash
# pick a main push run id and a branch run id from the list, then:
gh run view <RUN_ID> -R whyeventry0103/cs4603-pa4 --json jobs \
  -q '.jobs[] | "\(.name): \(.conclusion)"'
```

**Expect:** for a `main` run, `lint-and-test: success` and `deploy: success`. For a
feature-branch or `workflow_dispatch` run, `deploy: skipped`.

**In the UI:** open `https://github.com/whyeventry0103/cs4603-pa4/actions`. Each
run shows the two jobs; click a main run to see the deploy step print the model
version and endpoint status.

> Note: this is your private fork. Actions, the two repo secrets
> (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`), and the runs all live there. Confirm the
> secrets exist with: `gh secret list -R whyeventry0103/cs4603-pa4`.

---

## Bonus B. `databricks-agents` deployment + Review App

**What you are checking:** the agent endpoint is READY, and human feedback was
recorded in an MLflow experiment.

```bash
curl -s -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  "$DATABRICKS_HOST/api/2.0/serving-endpoints/agents_cs4603-default-pa4_document_analyst_chat" \
| python3 -c "import sys,json;d=json.load(sys.stdin);print('state:',d['state']['ready'],'| serving:',d['config']['served_entities'][0]['entity_name'])"
```

**Expect:** `state: READY | serving: cs4603.default.pa4_document_analyst_chat`

**Confirm the feedback traces:**

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
import mlflow; mlflow.set_tracking_uri("databricks")
from databricks.sdk import WorkspaceClient
u = WorkspaceClient().current_user.me().user_name
exp = mlflow.get_experiment_by_name(f"/Users/{u}/pa4_agent_reviews")
ts = mlflow.search_traces(experiment_ids=[exp.experiment_id])
print("traces with feedback:", len(ts))
PY
```

**Expect:** `traces with feedback: 3` or more (each query you rated adds traces).

**In the UI:**
- Serving > `agents_cs4603-default-pa4_document_analyst_chat` shows the endpoint,
  and its detail page links to the **Review App**. Open the Review App to chat with
  the agent and leave thumbs up/down ratings yourself.
- Experiments (left nav, under Machine Learning) > `pa4_agent_reviews` > Traces tab.
  Each trace has an Assessments panel showing the logged rating and comment.

---

## Bonus C. Standalone MCP server as a Databricks App

**What you are checking:** the MCP server runs as its own Databricks App with a
reachable HTTPS URL, and the agent can reach it over HTTP.

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
from databricks.sdk import WorkspaceClient
for a in WorkspaceClient().apps.list():
    print("app:", a.name, "| compute:", a.compute_status.state, "| url:", a.url)
PY
```

**Expect:**

```
app: cs4603-mcp-tools | compute: ComputeState.ACTIVE | url: https://cs4603-mcp-tools-...databricksapps.com
```

> **If it says `STOPPED`:** Databricks Apps auto-stop when idle. Start it and wait
> about a minute:
> ```bash
> .venv/bin/python -c "from databricks.sdk import WorkspaceClient; WorkspaceClient().apps.start('cs4603-mcp-tools'); print('starting')"
> ```

**Confirm the app front door responds** (a plain token gets 401, which is the
intended OAuth security boundary, so the URL is reachable and protected):

```bash
curl -s -o /dev/null -w "GET / -> HTTP %{http_code}\n" "https://cs4603-mcp-tools-7474646126734343.aws.databricksapps.com/"
```

**Expect:** `HTTP 302` (redirect to the OAuth login) or `HTTP 200` when signed in.
This proves the App is live and protected.

**Prove the HTTP tool transport works end to end** (runs the standalone server
locally and connects the graph to it over streamable HTTP, the same code path the
remote App uses):

```bash
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
import subprocess, sys, os, time
from agent.graph import load_mcp_tools
from agent.utils import run_coro_sync
p = subprocess.Popen([sys.executable, "deployment/mcp_app/app.py"],
                     env={**os.environ, "DATABRICKS_APP_PORT": "8199"},
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(6)
try:
    tools = load_mcp_tools(mcp_url="http://127.0.0.1:8199", token="")
    print("remote (HTTP) tools:", sorted(t.name for t in tools))
    calc = next(t for t in tools if t.name == "calculate")
    print("remote calculate:", run_coro_sync(calc.ainvoke({"expression": "16.91 * (1.08 ** 3)"})))
finally:
    p.terminate()
PY
```

**Expect:** the five tool names, and `remote calculate: [... '16.91 * (1.08 ** 3) =
21.3017' ...]`. If you stop the app (or the local process), this step fails, which
is the availability trade-off of decoupling the tool service.

**In the UI:** Compute > Apps (or search "Apps") > `cs4603-mcp-tools`. It shows the
Running state, the URL, deployment history, and logs.

---

## One-shot verification

To run the machine-checkable parts in one go (gate + live artifacts):

```bash
set -a; source .env; set +a
.venv/bin/ruff check . && .venv/bin/python -m pytest -q
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
from databricks.sdk import WorkspaceClient
from client.sdk import DocumentAnalystClient
import requests, os
w = WorkspaceClient(); h = os.environ["DATABRICKS_HOST"]; t = os.environ["DATABRICKS_TOKEN"]
idx = requests.get(f"{h}/api/2.0/vector-search/indexes/cs4603.default.pa4_analyst_index",
                   headers={"Authorization": f"Bearer {t}"}).json()
print("VS index :", idx["delta_sync_index_spec"]["embedding_source_columns"][0]["name"],
      "ready", idx["status"]["ready"])
print("Part 2   :", w.serving_endpoints.get("pa4-document-analyst").state.ready)
print("Bonus B  :", w.serving_endpoints.get("agents_cs4603-default-pa4_document_analyst_chat").state.ready)
print("Bonus C  :", [str(a.compute_status.state) for a in w.apps.list() if a.name == "cs4603-mcp-tools"][0])
print("live ask :", DocumentAnalystClient("pa4-document-analyst").ask("What was net revenue in FY2023?")[:80])
PY
```

**Expect:** ruff clean, all tests pass, the index embedding column is
`chunk_to_embed` and ready, both endpoints READY, the app ACTIVE, and a cited live
answer.

If every block above matches its "Expect", the whole assignment (Parts 1 to 3 and
Bonuses A, B, C) is verifiably in place.
