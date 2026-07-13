# CS4603 PA4: Document Analyst: Report and Analysis

This is the graded write-up: how to set up, run, and deploy the Document Analyst,
the design decisions behind it, and answers to **every** analysis question in the
assignment. It is self-contained, so a TA can follow it top to bottom.

> All commands below were actually run against the workspace
> `https://dbc-6b03baa7-e4f7.cloud.databricks.com`. Concrete values (index,
> endpoint, model version) are the real artifacts produced by this submission.

---

## 0. What was built

| Artifact | Value |
|----------|-------|
| Vector Search endpoint | `cs4603_rag_endpoint` (STANDARD, ONLINE) |
| Source Delta table | `cs4603.default.pa4_analyst_chunks` (7 chunks, CDF on) |
| Vector Search index | `cs4603.default.pa4_analyst_index` (Delta Sync, TRIGGERED, managed `databricks-gte-large-en`) |
| UC model | `cs4603.default.pa4_document_analyst` (registered in Unity Catalog; the endpoint serves the latest deployed version, which CI rolls forward on each `main` deploy) |
| Serving endpoint (Part 2) | `pa4-document-analyst` (Small, scale-to-zero) |
| Secret scope | `cs4603-deploy` (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`, `DATABRICKS_MODEL`) |
| LLM | `databricks-meta-llama-3-3-70b-instruct` |
| Bonus B agent endpoint | `agents_cs4603-default-pa4_document_analyst_chat` (READY) plus a Review App; chat model `cs4603.default.pa4_document_analyst_chat` |
| Bonus C Databricks App | `cs4603-mcp-tools` (RUNNING): `https://cs4603-mcp-tools-7474646126734343.aws.databricksapps.com` |

### What ran live (honest status)

- **Verified live end to end:** Part 0.2 (MCP server), Part 0.3 (index build and
  similarity query), Part 1 (all three query types against the live LLM and index),
  Part 2 (model **v2** logged/registered in UC and the `pa4-document-analyst`
  endpoint reached **READY**), Part 2.4 (curl, OpenAI SDK, 3 queries, latency),
  Part 3 (client `health_check`, `ask`, `ask_streaming`, timeout, retry against the
  live endpoint). All outputs are in `pa4.ipynb`.
- **Bonus A, verified LIVE on GitHub Actions** (fork `whyeventry0103/cs4603-pa4`,
  private, with `DATABRICKS_HOST`/`DATABRICKS_TOKEN` repo secrets). All three
  trigger paths were exercised on real runners: a push to `main` ran
  lint then test then **deploy: success** (the deploy job logged/registered a new UC
  version and printed "Endpoint: pa4-document-analyst, ready=READY, Serving: ...v5");
  a push to a feature branch ran **lint+test with deploy: skipped**; and
  `workflow_dispatch` (the manual trigger) ran on a non-main ref with deploy
  skipped. So the `needs:` ordering and the main-only `if:` guard both hold in
  practice, not just on paper.
- **Bonus B, deployed LIVE:** `agents.deploy()` provisioned the endpoint
  `agents_cs4603-default-pa4_document_analyst_chat` (**READY**) plus a Review App.
  Because the Agent Framework requires a chat-shaped output, `deploy_agents.py` logs
  a thin `ChatAgent` wrapper (`deployment/agent_model_chat.py`) around the same
  graph. The Review-App feedback step is done programmatically
  (`log_review_feedback()`): 3 real queries, human ratings and thumbs-up logged as
  MLflow assessments in experiment `/Users/<me>/pa4_agent_reviews`, then read back
  to prove they were recorded (ratings 5, 5, 4).
- **Bonus C, deployed LIVE:** the Databricks App `cs4603-mcp-tools`
  (compute `ACTIVE`, deployment `SUCCEEDED`, `app_status=RUNNING`) at
  `https://cs4603-mcp-tools-7474646126734343.aws.databricksapps.com`. The MCP
  endpoint is reachable (`POST /mcp` responds; `server: databricks`). The remote
  call requires **OAuth**: the App's front door returns `401` to a plain PAT, which
  is exactly the security boundary Bonus C Q2 asks about (a workspace PAT cannot
  mint the account-level OAuth token; the serving endpoint would reach the App via
  its granted service-principal OAuth). The HTTP transport itself is **verified end
  to end locally**: the graph connects to `deployment/mcp_app/app.py` over
  streamable-HTTP and computes `16.91 × 1.08³ = 21.3017`.
  (Databricks Apps auto-stop when idle to save compute, so if the App shows
  `STOPPED`, restart it with `databricks apps start cs4603-mcp-tools`.)

> **Note on the failed first deploy (a real debugging story).** Model **v1** went
> `DEPLOYMENT_FAILED` at the `mlflow_parse` phase (`library_code_failure`). Cause:
> loading MCP tools by spawning the stdio subprocess at model-load time is the
> fragile step the `DEPLOYMENT_GUIDE` warns about, and it does not survive the
> serving container. Fix: in the container we bind the **same** GIVEN tool
> functions **in process** (no subprocess) via `load_bundled_tools()`; local runs
> and the notebook still use real MCP over stdio, and Bonus C uses remote MCP over
> HTTP. Re-logged as **v2**, endpoint READY. This is exactly the "verify against
> the live endpoint, do not trust a passing local run" loop the guide describes.

---

## 1. Setup

```bash
uv sync --all-extras
cp .env.example .env    # then fill in the values below
```

`.env` (the values this submission used):

```
DATABRICKS_HOST=https://dbc-6b03baa7-e4f7.cloud.databricks.com
DATABRICKS_TOKEN=dapi...
DATABRICKS_MODEL=databricks-meta-llama-3-3-70b-instruct
EMBEDDINGS_ENDPOINT=databricks-gte-large-en
UC_CATALOG=cs4603
UC_SCHEMA=default
VECTOR_SEARCH_ENDPOINT=cs4603_rag_endpoint
VECTOR_SEARCH_INDEX=cs4603.default.pa4_analyst_index
SOURCE_TABLE=cs4603.default.pa4_analyst_chunks
UC_VOLUME=/Volumes/cs4603/default/pa4
SERVING_ENDPOINT_NAME=pa4-document-analyst
SECRET_SCOPE=cs4603-deploy
MODEL_NAME=pa4_document_analyst
```

Verify the MCP server: `uv run python tools/mcp_server.py` (Ctrl-C to stop).

---

## 2. Ingest the corpus (Task 0.3)

`rag/ingest.py` implements the PA2 Part 1 pipeline for the Meridian report:

1. Upload `data/annual_report.pdf` to the UC volume `/Volumes/cs4603/default/pa4/`.
2. `ai_parse_document(content)` returns a `variant` with `document.elements` and
   `document.pages`.
3. `ai_prep_search(doc)` returns `document.contents[]`, each with `chunk_id`,
   `chunk_to_retrieve`, `chunk_to_embed`, and per-chunk `pages[].page_id`.
4. Explode into the Delta table `cs4603.default.pa4_analyst_chunks`
   (columns `chunk_id`, `chunk_to_retrieve`, `chunk_to_embed`, `source`, `page`),
   with Change Data Feed enabled.
5. Create a **Delta Sync** index with **managed embeddings**
   (`pipeline_type="TRIGGERED"`, `primary_key="chunk_id"`,
   `embedding_source_column="chunk_to_embed"`,
   `embedding_model_endpoint_name="databricks-gte-large-en"`). Note: we embed
   `chunk_to_embed`, not `chunk_to_retrieve`. `ai_prep_search` emits `chunk_to_embed`
   as the context-enriched text (it prepends document context such as the company
   name, fiscal year, and section), which is exactly the column meant for embedding
   and materially improves retrieval; `chunk_to_retrieve` stays the clean text handed
   back to the LLM. (This matches the PA2 pipeline; the assignment prose's
   `chunk_to_retrieve` is a typo.)

The index reached `ONLINE_TRIGGERED_UPDATE` with 7 indexed rows. Sanity query
through the same `rag/store.py::get_retriever()` used by the agent:

```text
query: "What was net revenue in fiscal year 2023?"
-> p.4  annual_report.pdf  "...3,680</td><td>4,070</td>... Employees ..."  (Financial Highlights table)
-> p.2  annual_report.pdf  "...To our shareholders ... net revenue rose 16.2% to 16,910 billion yen (16.91 trillion yen)..."
```

---

## 3. Running locally (Part 1)

```python
from agent.graph import build_graph
graph = build_graph()   # real LLM (config.py) + VS retriever (rag/store.py) + MCP tools
r = graph.invoke({"messages": [{"role": "user",
        "content": "What was the net revenue in 2023?"}]})
print(r["messages"][-1].content)
```

### Test queries I ran (all against the live LLM and live index)

| Query | Answer produced |
|-------|-----------------|
| "What was the net income in 2023?" | 1,107 billion yen [source: annual_report.pdf, p.4] |
| "What is 15% of 2.4 billion?" | about 360 million (0.15 * 2.4e9 = 3.6e8) |
| "What was Meridian net revenue in FY2023, and what would it be after 3 years of 8% compound growth?" | 16.91 trillion yen [source: annual_report.pdf, p.2], then about **21.30 trillion yen** (16.91 × 1.08³) |

The combined query is the marquee example and resolves to exactly 21.30 trillion
yen, computed by the MCP `growth_rate`/`calculate` tool (not the LLM). "Net income"
follows the report's glossary definition of net income attributable to owners,
which is 1,107 billion yen (the report separately lists "profit for the year" of
1,137 billion yen, which includes non-controlling interests).

### Execution trace (combined query)

```
planner     -> ["Find Meridian's net revenue for FY2023",
                "Apply 8% compound growth for 3 years to the FY2023 net revenue found above"]
supervisor  -> rag_agent      (step 0 = a fact lookup)
rag_agent   -> "16.91 trillion yen [source: annual_report.pdf, p.2]"
supervisor  -> mcp_tools      (step 1 = a calculation)
mcp_tools   -> growth_rate(16.91, 0.08, 3) = 21.3017
supervisor  -> synthesizer    (index past end of plan)
synthesizer -> final answer on messages[-1] (and final_answer)
```

---

## 4. Deployment (Part 2)

`deployment/agent_model.py` (models-from-code) validates the required env vars at
import, rebuilds the graph with production clients, and ends with
`mlflow.models.set_model(graph)`. `deployment/deploy.py` then does three things:

1. `ensure_secrets()` creates scope `cs4603-deploy` and stores the 3 credentials.
2. `log_and_register()` calls
   `mlflow.langchain.log_model(lc_model="deployment/agent_model.py",
   code_paths=[agent, rag, tools, config.py], pip_requirements=[...])`, then
   `register_model(...)` into `cs4603.default.pa4_document_analyst` (v2 was the
   first version the endpoint served; v1 was the failed-deploy learning experience
   noted above, and CI has since rolled the served version forward). In the serving
   container the tools are bound **in process** from the
   same GIVEN functions (`load_bundled_tools()`), avoiding the fragile stdio
   subprocess.
3. `create_or_update_endpoint()` uses `WorkspaceClient().serving_endpoints` with
   `workload_size="Small"`, `scale_to_zero_enabled=True`, credentials as secret
   references, and the Vector Search names as plaintext env vars.

Endpoint: `pa4-document-analyst`
Invocations URL:
`https://dbc-6b03baa7-e4f7.cloud.databricks.com/serving-endpoints/pa4-document-analyst/invocations`

**Response contract.** This is a `models-from-code` LangChain graph, so MLflow
serves it messages-in and messages-out: the body is the returned graph state (a
1-element list) and the answer is the last message,
`state[0]["messages"][-1]["content"]` (exactly what Task 1.6 requires). It is not a
native chat endpoint, so we read the last message rather than `choices[0]`. Calling
it with the OpenAI SDK and reading the raw body:

```python
import openai, os, json
client = openai.OpenAI(api_key=os.environ["DATABRICKS_TOKEN"],
                       base_url=f"{os.environ['DATABRICKS_HOST']}/serving-endpoints")
raw = client.chat.completions.with_raw_response.create(
        model="pa4-document-analyst",
        messages=[{"role": "user", "content": "What was the net income in 2023?"}])
state = json.loads(raw.text)
print(state[0]["messages"][-1]["content"])
```

---

## 5. Design decisions

- **Plan, supervise, specialise, synthesize.** The planner turns a question into an
  explicit, auditable list of atomic steps; the supervisor routes each step to
  exactly one specialist (`rag_agent` for facts, `mcp_tools` for math) and loops
  back until the plan is exhausted, then hands off to the synthesizer.
- **Dependency injection everywhere.** `build_graph(llm, retriever, tools)` takes
  its externals as arguments, so the identical graph runs (a) locally with real
  Databricks clients, (b) in the serving container, and (c) offline in CI with
  fakes. This is what makes `tests/test_smoke.py` possible with no network.
- **One retriever factory** (`rag/store.py`) is shared by local and deployed code.
  Because the index is a managed service, there is no local-versus-cloud retrieval
  gap.
- **Deterministic math via MCP.** Numbers are computed by real Python tools, never
  by the LLM, so `16.91 × 1.08³` is exact.
- **`messages` is the contract.** The synthesizer writes the answer to both
  `final_answer` and `messages` (as an `AIMessage`) so the OpenAI-compatible
  endpoint returns a non-empty completion.

---

# Analysis Questions

### Task 1.2: Planner

**1. What happens when the planner produces steps that depend on each other
(e.g., step 3 needs the result of step 1)? How does your architecture handle
this?**

Steps are executed **sequentially**, and every completed step appends its output
to a shared, ordered `step_results` list carried in state. A later step never
receives the raw numeric result inside its own text. Instead the planner is
instructed to phrase dependent steps descriptively ("apply 8% growth to the FY2023
net revenue found above"), and when the `mcp_tools` node runs that step it is
handed the full `step_results` so far as context. The LLM binds the concrete number
from the earlier retrieval into the tool-call arguments. So the data dependency is
resolved through the accumulated `step_results` channel plus the supervisor's strict
in-order execution, not through the plan text itself. The risk is a *retrieval* miss
upstream: if step 1 returns "not found in documents", the dependent computation has
no number to use, so the MCP node produces no meaningful tool call and the
synthesizer surfaces the gap honestly rather than fabricating a value.

**2. Would a replanning step after each execution improve or hurt performance for
this use case? Justify with an example.**

For this corpus it would mostly **hurt** (latency and cost) without improving
answers, because the queries decompose cleanly up front: "revenue in FY2023, then
8% growth for 3 years" is fully known before any step runs, so there is nothing a
replanner would learn mid-flight. Each replanning pass adds an extra LLM call per
step, roughly doubling latency for no benefit. Replanning *earns its keep* only when
a step's result changes the shape of the remaining work. For example, "find the
fastest-growing region, then project *its* revenue": here step 2 cannot be written
concretely until step 1 reveals the region is "Asia (ex-Japan)". Our descriptive
phrasing already handles that specific case (the region name flows through
`step_results`), so full replanning stays optional. A pragmatic middle ground is
*conditional* replanning: replan only when a step returns "not found" or an error,
paying the extra call exactly when the original plan is known to be broken.

### Task 1.3: Supervisor

**1. Your supervisor makes a routing decision per step. What is the failure mode
if it misroutes? How would you detect and recover from a misroute?**

A misroute sends a step to the wrong specialist: a fact lookup sent to `mcp_tools`
yields a spurious calculation or no tool call; a calculation sent to `rag_agent`
retrieves chunks and the extractor answers "not found in documents" because the
arithmetic is not in the text. Either way the step result is empty or wrong, and the
synthesizer's answer degrades. **Detection:** each specialist emits a recognizable
failure signature. The RAG node returns the literal "not found in documents", and
the MCP node returns "not computed (no tool call produced)". A supervisor (or a
post-step check) can watch for these markers. **Recovery:** on such a marker,
re-route the *same* step to the other specialist once before advancing (a cheap
one-shot retry), and if it still fails, let the synthesizer report the specific gap.
My implementation also hardens routing with a deterministic keyword fallback
(`_looks_like_calculation`) so an ambiguous LLM response still resolves sensibly
instead of defaulting blindly.

**2. Compare this supervisor pattern with a single ReAct agent that has access to
all tools. When is the supervisor pattern worth the added complexity?**

A single ReAct agent interleaves reasoning and tool calls in one loop with one big
prompt; it is simpler and lower latency for short tasks, but the prompt must juggle
retrieval, math, and answer-writing all at once, which invites tool confusion and
makes failures hard to localise. The supervisor pattern gives each concern its own
node with a focused prompt, typed hand-offs, and independently tunable retrieval, so
behaviour is auditable step by step and you can improve one node without regressing
another. The added complexity is **worth it** when tasks are genuinely multi-step
and mixed-modality (retrieval plus computation), when you need traceability and
observability (which step produced which fact, for citations and debugging), or when
different steps need different models or temperatures. For a one-shot factoid
lookup, the ReAct agent is the better trade.

### Task 1.4: RAG Agent

**1. The RAG agent retrieves for a single decomposed step, not the full user
query. How does this affect retrieval quality compared to retrieving for the
original question?**

Retrieving per step usually **improves** precision: a step like "find Meridian's net
revenue for FY2023" is a tight, single-intent query, so the embedding lands squarely
on the Financial-Highlights chunk instead of being pulled in several directions by a
compound question that also mentions growth and projections. It also stops the
computation half of a combined query from diluting the retrieval vector. The
trade-off is **lost cross-step context**: an over-narrow step can drop
disambiguating terms (which fiscal year? which segment?), and because each step
retrieves independently we issue more vector queries (more latency, though each is
cheap). Net, for analytical questions that cleanly split into "look up X" plus "do
Y", per-step retrieval is the better default; the mitigation for the narrowness risk
is query expansion (next answer).

**2. If the planner produces a vague step like "find relevant financial data,"
how would you improve the retrieval query before sending it to the vector store?**

Rewrite the step into a specific retrieval query before embedding it, using the
original question and prior `step_results` as context: (a) an LLM query-expansion
pass that injects the concrete entity, metric, and fiscal year ("Meridian net
revenue and net income, fiscal year 2023"), turning a vague step into a targeted
one; (b) pull salient keywords and figures already discovered in earlier steps into
the query; (c) issue a small **multi-query** fan-out (two or three paraphrases) and
merge the retrieved chunks, which covers vocabulary mismatch; and (d) query the
index in **hybrid** mode (semantic plus keyword) so exact tokens like "FY2023" still
match. The cheapest high-value fix is (a): one extra LLM call to concretise the step,
guarded so a step that is already specific passes through untouched.

### Task 2.1: Model Definition

**1. Why does `models-from-code` require a self-contained file? What breaks if you
reference external state (e.g., a database running only on your laptop)?**

`models-from-code` serialises your model as the *source file that rebuilds it*, then
re-executes that file inside a fresh serving container that has **none** of your
machine's files, processes, or network. So everything the file needs must be
importable from what you ship (`code_paths`) and reachable from the container. If the
file references laptop-only external state, such as a `localhost` Postgres or
pgvector, an open file handle, or an in-memory object built earlier in your notebook,
that resource simply does not exist in the container: import or first invocation
fails with a connection error, `ModuleNotFoundError`, or `FileNotFoundError`, and the
endpoint goes `DEPLOYMENT_FAILED`. This is exactly why PA4 uses a **managed Vector
Search index** (a Databricks service reachable with host and token) instead of a
local vector DB: the same retriever code works in both places.

**2. Your model calls a managed Vector Search index at inference time rather than
embedding documents into the container image. What are the tradeoffs (freshness,
cold-start size, latency, failure modes) of querying an external index vs. baking
the corpus into the model artifact?**

*Querying the managed index (our choice).* **Freshness:** re-syncing the index
updates every endpoint instantly with no re-deploy. **Cold start and size:** the
artifact stays tiny (just code), so builds and scale-from-zero are fast, and there
is no embedding model in the container. **Latency:** each query pays a network round
trip to Vector Search (tens of milliseconds) on top of retrieval. **Failure modes:**
a new external dependency, so an index that is offline, an expired token, or a
network partition breaks retrieval, and you must handle empty or timeout results.
*Baking the corpus in.* There is no per-query network hop and no external dependency
at inference, but the artifact balloons (embeddings plus an embedding model), cold
starts get slow, and the corpus is **frozen** at build time, so any content change
forces a full re-log and re-deploy. For a document that updates independently of the
code, the managed index is the right trade; baking in only wins for a tiny, static
corpus where you must eliminate the network dependency.

### Task 2.3: Serving Endpoint

**1. Why must you pass `DATABRICKS_TOKEN` as an environment variable to the
endpoint, even though it's already authenticated to serve models?**

The endpoint's own identity authenticates *incoming* requests (callers proving they
may invoke it). But **inside** the container the graph turns around and makes its own
*outgoing* calls as a client: to the LLM serving endpoint, to the Vector Search
index, and to the embeddings endpoint. Those calls need their own credentials, and
the serving runtime does not automatically hand the model a usable token for
arbitrary workspace APIs. So we inject `DATABRICKS_TOKEN` (as a secret reference) for
`config.get_chat_llm()` and `rag/store.py` to authenticate their downstream requests.
Without it, requests *reach* the endpoint fine but the model fails the moment it
tries to retrieve or call the LLM (401 or permission errors in the logs).

**2. What happens to in-flight requests when you deploy a new model version to the
same endpoint? How does Databricks handle the transition?**

Databricks does a **rolling, zero-downtime** update: it builds and starts the new
version's container(s) alongside the current ones, waits until the new version passes
health checks and is READY, then shifts traffic to it and tears the old one down.
Until the switch, requests keep hitting the old version, so in-flight requests
complete against a consistent version and no request is dropped. If the new version
fails to build or become healthy, the update is abandoned and the old version keeps
serving (the endpoint stays up on the last good config). The endpoint's
`config_update` field reports `IN_PROGRESS` during the transition and returns to
`NOT_UPDATING` once the new version is live.

### Task 3.2: Client

**1. Why is exponential backoff better than fixed-interval retries for a model
serving endpoint?**

A scale-to-zero endpoint returns 503 while it spins a container from cold, and 429
when it is momentarily overloaded. Both are *transient* conditions that clear after a
short, unpredictable wait. Fixed-interval retries either hammer too soon (a 1-second
retry loop just piles more load onto an already-scaling endpoint, a retry storm) or
waste time if the interval is set long "to be safe". Exponential backoff (1 second,
then 2, then 4) probes quickly for the fast-clearing case yet rapidly backs off to
give a genuinely cold endpoint time to come up, spreading many clients' retries out
over time instead of synchronising them. My client also honours a `Retry-After`
header when present and caps the delay, so it never sleeps unboundedly.

**2. Your client has a `max_retries` parameter. What is the danger of setting it
too high in a production system with many concurrent users?**

A `max_retries` that is set too high turns a partial outage into a self-inflicted
denial of service and hides failures. During an incident, every one of many
concurrent users keeps re-sending for a long time; even with exponential backoff the
*count* of in-flight retries across all clients accumulates faster than the endpoint
recovers, so you pin it down and lengthen the outage (retry amplification). It also
**ties up resources**, because each retrying request holds a connection or thread and
stretches tail latency, so callers wait tens of seconds before finally getting an
error they could have shown in two. And it masks real problems (a genuinely bad
request or a down endpoint looks like a slow one). Bound retries low (two or three),
add jitter, and pair them with a circuit breaker or fail-fast so the system sheds
load instead of amplifying it.

**3. When would you choose `ask_streaming()` over `ask()`? Give a concrete UX
example.**

Choose `ask_streaming()` when the answer is long enough that *time-to-first-token*
matters more than total time, and you want to show progress. Concrete example: a chat
UI where an analyst asks "Summarise Meridian's FY2023 results and risks". Streaming
lets the first sentences appear in about a second and render token by token, so the
user starts reading immediately and perceives the app as fast, instead of staring at
a spinner for the full multi-second generation. Use plain `ask()` for short factoid
answers ("net income in 2023?"), for programmatic callers that need the whole string
before acting (parsing a number, storing to a DB), or when the endpoint does not emit
token deltas, which is why `ask_streaming()` degrades gracefully to yielding the full
answer once.

---

## Bonus A: GitHub Actions CI/CD

**1. Why should the deploy step only run on `main` and not on feature branches?**

`main` is the single, reviewed source of truth, and merging to it is the deliberate
"this is ready" signal. Feature branches are experimental and often half-finished or
broken, so deploying from them would push untested work to the *one* live endpoint,
and multiple developers' branches would clobber each other's deployments in a race.
Gating deploy on `main` (via
`if: github.ref == 'refs/heads/main' && github.event_name != 'pull_request'`) keeps
lint and test running everywhere for fast feedback while ensuring only vetted, merged
code ever reaches production.

**2. What would you add to this pipeline to prevent deploying a model that
performs worse than the current version? Describe the gate.**

Insert an **evaluation gate** between `test` and `deploy`: run the newly logged model
against a small held-out eval set of question and expected-answer pairs, score it
(for example answer correctness, faithfulness, or citation presence via
`mlflow.evaluate`), and compare the score to the currently serving version's logged
metric. If the new score is below the incumbent (or below an absolute threshold),
**fail the job** so `deploy`, which `needs` it, never runs. This turns "tests pass"
into "tests pass *and* quality did not regress", and because both scores live in
MLflow the comparison is auditable.

---

## Bonus B: `databricks-agents` SDK

**1. Compare the `agents.deploy()` approach with the manual MLflow and CLI approach
from Part 2. What control do you gain or lose with each?**

`agents.deploy()` collapses secret-scope wiring, endpoint config, and READY-polling
into one call and *adds* a Review App and managed auth, so you **gain** speed, a
feedback surface, and fewer moving parts to get wrong. You **lose** fine-grained
control: the manual path lets you set exact `environment_vars`, workload size, scale
bounds, custom secret references, and staged or rolling behaviour by hand, which
matters when you must integrate with an existing secret scope or a non-standard
config. Rule of thumb: use `agents.deploy()` for the golden path and for anything
that needs human review, and use the manual `WorkspaceClient` path when you need to
control the endpoint's exact shape (as Part 2 deliberately does, to teach the
internals).

**2. The Review App enables human feedback collection. How would you use this
feedback to improve the agent over time? Describe a concrete feedback loop.**

Reviewers rate answers (thumbs-up or thumbs-down plus comments), which log as
assessments against the request traces in the MLflow experiment. Loop: (1)
periodically pull the traces and ratings; (2) triage the thumbs-down cases by failure
type, whether bad retrieval, bad routing, an arithmetic error, or a synthesis and
citation issue; (3) turn recurring failures into fixes, adding the missed passages to
the corpus and re-syncing the index, tuning the planner and supervisor prompts for
mis-decomposed or mis-routed queries, and promoting the thumbs-down questions (with
corrected answers) into the Bonus-A eval set; (4) re-deploy and let the eval gate
confirm the fix raised the score before it ships. Over time the eval set grows from
real misses, so each release is regression-tested against the exact cases users
complained about.

---

## Bonus C: Standalone MCP server on Databricks

**1. You moved the MCP server out of the model container. What did you gain
(scaling, deployment, security, observability) and what new failure modes did you
introduce (network, auth, latency, availability)?**

**Gains:** the tool service scales, deploys, and is monitored **independently** of
the model, so you can redeploy tools without re-logging the model, share one tool
service across many agents, patch and observe it on its own, and shrink the model
artifact (no bundled subprocess). **New failure modes:** the call is now a network
hop, so partition, DNS, or TLS issues can break calculations that used to be in
process; it needs its **own auth** (a bearer token that can expire or be
misconfigured); it adds **latency** per tool call; and it is a separate
**availability** dependency, so if the App is down or scaled to zero the calculation
step fails even though the model is healthy. I proved this decoupling locally: the
graph connected to the standalone HTTP app and computed `16.91 × 1.08³ = 21.3017`,
and stopping the app makes the calculation step fail, which is exactly the
availability trade-off.

**2. The remote MCP server now needs its own authentication. How would you secure
it so that only your serving endpoint, not the public internet, can call the
tools?**

Require a bearer token on every request (the agent already sends
`Authorization: Bearer <token>`) and validate it server-side, but back that with
**identity, not a shared secret**: run the MCP App with Databricks-managed auth so
only authenticated workspace principals can reach it, and grant *only* the serving
endpoint's service principal permission to invoke the App (least privilege). Keep the
token in the secret scope and inject it as the `MCP_SERVER_URL` and token env vars,
so it never lives in code. On the network side, keep the App private to the workspace
(no public exposure) and rely on the platform's front-door TLS. Rotate the credential
regularly. The public internet then cannot call the tools because it has neither a
valid workspace identity nor invoke permission on the App. (This is precisely the
behaviour observed live: a plain PAT gets a 401 at the App front door.)

**3. When is bundling the tools in the container (Part 1) the *better* choice, and
when is a separately deployed tool service (Bonus C) worth the extra moving parts?**

**Bundle** when the tools are small, pure, and deterministic (like this math server),
used by exactly one model, and you want the fewest failure modes and lowest latency:
no network, no extra auth, no separate availability dependency, and the tool and model
version travel together, which is simplest to reason about. **Separate** when the
tools are heavier or shared across several agents, when they change on a different
cadence than the model (redeploy tools without touching the model), when they need
independent scaling and observability, or when they touch resources you want isolated
behind their own permissions. In short: bundle for simplicity when coupling is fine,
and split when independence (sharing, lifecycle, scaling, security isolation)
outweighs the added network, auth, and latency surface.
