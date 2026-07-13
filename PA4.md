# PA4: The Complete Book

### A from-scratch guide to building and deploying the Document Analyst on Databricks

This document is written to be read in one sitting, top to bottom. By the end you
should understand not just *what* the code does but *why* every piece exists, how
the pieces fit together, and how to rebuild the whole thing yourself. Each section
follows the same rhythm:

1. **The concept.** What this piece is and why it matters.
2. **How to implement it.** The design decisions and the approach, in plain words.
3. **The code.** The actual implementation, annotated.

Code blocks are the real, working files from this submission. Where a file is long,
the important parts are shown inline and the rest is summarized.

---

## Table of contents

- [Chapter 0. The big picture](#chapter-0-the-big-picture)
- [Chapter 1. Concepts you must hold in your head](#chapter-1-concepts-you-must-hold-in-your-head)
- [Chapter 2. Part 0: setup, the MCP server, and ingestion](#chapter-2-part-0-setup-the-mcp-server-and-ingestion)
- [Chapter 3. Part 1: the multi-agent app](#chapter-3-part-1-the-multi-agent-app)
- [Chapter 4. Part 2: deployment on Databricks](#chapter-4-part-2-deployment-on-databricks)
- [Chapter 5. Part 3: the Python client SDK](#chapter-5-part-3-the-python-client-sdk)
- [Chapter 6. Bonus A: CI/CD with GitHub Actions](#chapter-6-bonus-a-cicd-with-github-actions)
- [Chapter 7. Bonus B: deploy with the databricks-agents SDK](#chapter-7-bonus-b-deploy-with-the-databricks-agents-sdk)
- [Chapter 8. Bonus C: the standalone MCP server as a Databricks App](#chapter-8-bonus-c-the-standalone-mcp-server-as-a-databricks-app)
- [Chapter 9. The debugging playbook](#chapter-9-the-debugging-playbook)
- [Chapter 10. Command and file cheat sheet](#chapter-10-command-and-file-cheat-sheet)

---

## Chapter 0. The big picture

### What you are building

A **Document Analyst**: a system that answers questions about a company's annual
report, including questions that mix two very different skills:

> "What was Meridian's net revenue in FY2023, and what would it be after 3 years of
> 8% compound growth?"

Answering this needs (1) a **fact lookup** in a document ("net revenue in FY2023 was
16.91 trillion yen") and (2) a **calculation** ("16.91 times 1.08 cubed"). A single
chatbot tends to hallucinate the arithmetic and lose the citation. The Document
Analyst instead splits the work across cooperating agents, each doing one job well.

### The shape of the system

```
User query
   |
   v
 Planner  ->  Supervisor  ->  [ RAG agent | MCP tools ]  ->  Synthesizer  ->  Answer
                  ^                       |
                  |_______________________|
                    (loop until all steps done)
```

- **Planner** breaks the question into a short ordered list of atomic steps.
- **Supervisor** looks at the current step and routes it: facts go to the RAG agent,
  math goes to the MCP tool node, and when all steps are done it routes to the
  synthesizer.
- **RAG agent** retrieves the relevant chunks from a Databricks Vector Search index
  and extracts one cited fact.
- **MCP tools** run deterministic Python math (from a Model Context Protocol server)
  so numbers are exact.
- **Synthesizer** stitches the collected results into one clear, cited answer.

### The three deliverable layers

1. **Part 1 (build):** the LangGraph multi-agent app that runs locally.
2. **Part 2 (deploy):** package that app as an MLflow model and serve it on a
   Databricks Model Serving endpoint.
3. **Part 3 (consume):** a Python client SDK any application can use to call the
   deployed endpoint reliably.

Then three bonuses harden it into something production-shaped: CI/CD (A), a one-call
deploy path with human feedback (B), and a decoupled tool service (C).

### The single most important design idea

Everything hangs on **dependency injection**. The graph is built by one function,
`build_graph(llm, retriever, tools)`, that takes its external dependencies as
arguments. That one decision buys you three things at once:

- Locally, you pass real Databricks clients.
- In the serving container, you pass the same real clients (the container has network
  and a token).
- In tests and CI, you pass fakes, so the whole graph runs offline with no network.

Hold that idea. It is why the same code path serves every environment and why the
project is testable at all.

---

## Chapter 1. Concepts you must hold in your head

You do not need to be an expert in these before starting, but you should recognize
each one when it appears.

### 1.1 LangGraph: state, nodes, edges

LangGraph models a computation as a **graph of nodes** that read and write a shared
**state**. Three primitives are enough for this whole project:

- **State schema.** A `TypedDict` describing the fields that flow through the graph.
  A field can have a **reducer** that says how updates combine. The special
  `add_messages` reducer *appends* to a message list instead of replacing it.
- **Nodes.** Plain Python functions `state -> dict`. Whatever dict a node returns is
  merged into the state (using each field's reducer).
- **Edges.** Fixed edges (`A -> B`) and **conditional edges** (a function returns the
  name of the next node). Conditional edges are how the supervisor routes.

A graph is assembled with `StateGraph`, wired with `add_node` / `add_edge` /
`add_conditional_edges`, and finalized with `.compile()`. You then call
`graph.invoke({...})` and get the final state back, or `graph.stream({...})` to watch
each node's update as it happens.

### 1.2 RAG on Databricks Vector Search

**RAG** (retrieval-augmented generation) means: before asking the LLM, fetch the
relevant text from your own documents and put it in the prompt. The retrieval store
here is **Databricks Vector Search**, a managed service. The pipeline is:

1. Put the PDF in a **Unity Catalog Volume** (a governed file location).
2. **Parse** it into text with the SQL function `ai_parse_document`.
3. **Chunk** it into overlapping passages with `ai_prep_search`.
4. Write the chunks to a **Delta table** (with Change Data Feed enabled).
5. Create a **Delta Sync index** with **managed embeddings**: Databricks embeds each
   chunk for you using an embedding model endpoint, and keeps the index in sync with
   the table.

The payoff of using a managed index: it is reachable from anywhere with a host and a
token, so the *same* retriever code runs on your laptop and inside the deployed
container. There is no "local vs cloud" retrieval gap to bridge.

### 1.3 MLflow models-from-code and Model Serving

**MLflow** packages models so they can be versioned and served. The pattern used here
is **models-from-code**: instead of pickling an object, you point MLflow at a *Python
file that rebuilds the model when executed*. The file ends with
`mlflow.models.set_model(graph)` to tell MLflow what to serve.

Two things make this work in a real container:

- **`code_paths`**: a list of your local packages (`agent`, `rag`, `tools`,
  `config.py`) that MLflow copies into the container so imports resolve. Forget this
  and you get `ModuleNotFoundError: No module named 'agent'` at startup.
- **`pip_requirements`**: the dependencies to install, because inference cannot always
  guess extras like `databricks-vectorsearch`.

You then **register** the logged model into **Unity Catalog** and create a **Model
Serving endpoint** that runs it behind an HTTP API. The container is sandboxed: it has
none of your laptop's files, processes, or environment unless you ship them.

### 1.4 The Model Context Protocol (MCP)

**MCP** is a small protocol for exposing "tools" (typed functions) to an LLM app over
a transport. The provided `tools/mcp_server.py` exposes five deterministic math and
finance tools. Two transports matter here:

- **stdio**: the client launches the server as a subprocess and talks over stdin and
  stdout. Simple, but fragile inside a serving container.
- **streamable HTTP**: the server runs as a long-lived web service and clients connect
  over HTTP. This is how a real, decoupled tool service works (Bonus C).

A subtle but crucial fact: the `@mcp.tool()` decorator leaves the underlying Python
function callable as-is. That means you can also bind those same functions
**in process** as plain LangChain tools, with no subprocess and no protocol. This is
the key to a robust deployment (Chapter 4).

### 1.5 The serving contract: messages in, messages out

The deployed endpoint speaks an OpenAI-style chat protocol: a request arrives as
`{"messages": [...]}` and the response is read from the **last message** in the
returned state. This is why the graph's state keeps `messages` (with the
`add_messages` reducer) as the entry and exit channel, and why the synthesizer must
append its answer as an `AIMessage`. If you only set some custom `final_answer` field
and never touch `messages`, the endpoint returns an empty completion even though your
local state looks correct.

A models-from-code LangChain graph is served *messages-out*: the raw HTTP body is the
graph state (often wrapped in a one-element list), and the answer is
`state[0]["messages"][-1]["content"]`. It is not a native chat endpoint, so you read
the last message rather than `choices[0]`. Keep this distinction in mind for Part 2.4.

---

## Chapter 2. Part 0: setup, the MCP server, and ingestion

### 2.1 Environment and configuration

**Concept.** Every module needs credentials and endpoint names, but scattering
`os.environ` calls everywhere makes the code hard to test and easy to break. Centralize
configuration in one place, and load clients *lazily* so that merely importing a module
never needs the network.

**How to implement.** A single `config.py` (this file is provided) reads a `.env` with
`python-dotenv`, exposes a `get_settings()` that validates the required variables, and a
cached `get_chat_llm()` factory that returns a `ChatOpenAI` pointed at Databricks Model
Serving. The OpenAI-compatible surface matters: the deployed endpoint and the client SDK
all speak the same protocol.

**The code (`config.py`, provided).**

```python
from functools import lru_cache
from dotenv import load_dotenv
import os

load_dotenv()

def _require(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise OSError(f"Missing required environment variable: {name}. ...")
    return val

def get_settings() -> dict[str, str]:
    return {
        "host": _require("DATABRICKS_HOST").rstrip("/"),
        "token": _require("DATABRICKS_TOKEN"),
        "model": _require("DATABRICKS_MODEL"),
        "embeddings": os.environ.get("EMBEDDINGS_ENDPOINT", "databricks-gte-large-en"),
        "vs_endpoint": os.environ.get("VECTOR_SEARCH_ENDPOINT", ""),
        "vs_index": os.environ.get("VECTOR_SEARCH_INDEX", ""),
    }

@lru_cache(maxsize=1)
def get_chat_llm(temperature: float = 0.0):
    from langchain_openai import ChatOpenAI
    s = get_settings()
    return ChatOpenAI(
        model=s["model"],
        api_key=s["token"],
        base_url=f"{s['host']}/serving-endpoints",   # OpenAI-compatible Databricks surface
        temperature=temperature,
    )
```

Your `.env` (never committed; it is gitignored) holds the concrete values:

```
DATABRICKS_HOST=https://<your-workspace>.cloud.databricks.com
DATABRICKS_TOKEN=dapi...
DATABRICKS_MODEL=databricks-meta-llama-3-3-70b-instruct
EMBEDDINGS_ENDPOINT=databricks-gte-large-en
UC_CATALOG=cs4603
UC_SCHEMA=default
VECTOR_SEARCH_ENDPOINT=<your-vs-endpoint>
VECTOR_SEARCH_INDEX=<catalog>.<schema>.pa4_analyst_index
SOURCE_TABLE=<catalog>.<schema>.pa4_analyst_chunks
UC_VOLUME=/Volumes/<catalog>/<schema>/pa4
SERVING_ENDPOINT_NAME=pa4-document-analyst
SECRET_SCOPE=cs4603-deploy
MODEL_NAME=pa4_document_analyst
```

Install everything with `uv sync --all-extras`.

### 2.2 Task 0.2: verify the MCP tool server

**Concept.** The MCP server (`tools/mcp_server.py`, provided) exposes five tools over
stdio: `calculate`, `percentage_change`, `growth_rate`, `compare_values`, and
`unit_convert`. It uses a whitelisted AST evaluator instead of `eval()` so a malicious
expression can never run arbitrary code. Your graph will route calculation steps here so
numbers are computed by real Python, not guessed by the LLM.

**How to verify.** Just run it, then confirm the tools list and a call from a client.

```bash
uv run python tools/mcp_server.py     # starts the stdio server; Ctrl-C to stop
```

A quick programmatic check (this is exactly how the graph will load the tools):

```python
import sys, asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    client = MultiServerMCPClient({"analyst": {
        "command": sys.executable, "args": ["tools/mcp_server.py"], "transport": "stdio"}})
    tools = await client.get_tools()
    print(sorted(t.name for t in tools))
    calc = next(t for t in tools if t.name == "calculate")
    print(await calc.ainvoke({"expression": "16.91 * (1.08 ** 3)"}))   # -> 21.3017

asyncio.run(main())
```

Note the tool result is a list of content blocks like
`[{"type": "text", "text": "16.91 * (1.08 ** 3) = 21.3017"}]`, not a bare string. The
graph normalizes that later.

### 2.3 Task 0.3: ingest the corpus into Vector Search

**Concept.** You are given `data/annual_report.pdf`, the fictional FY2023 annual report
of Meridian Motor Corporation. To retrieve from it you must turn the PDF into an indexed,
embedded, searchable store. On Databricks the whole pipeline is SQL plus one index
creation call. This runs inside a Databricks notebook because it needs Spark and the
`ai_parse_document` / `ai_prep_search` functions.

**How to implement, step by step.**

1. **Upload the PDF** to a Unity Catalog Volume, for example `/Volumes/cs4603/default/pa4/`.
2. **Parse.** `ai_parse_document(content)` returns a `variant` with a nested structure:
   `document.elements[]` (each with `content` text and a `bbox` carrying a `page_id`) and
   `document.pages[]`.
3. **Chunk.** `ai_prep_search(doc)` takes the parsed variant and returns
   `document.contents[]`, where each entry already has `chunk_id`, `chunk_to_retrieve`,
   `chunk_to_embed`, and per-chunk `pages[].page_id`. This is exactly the shape a Delta
   Sync index wants.
4. **Explode into a Delta table** with `chunk_id`, `chunk_to_retrieve`, `chunk_to_embed`,
   plus `source` and `page` for citations. Turn on Change Data Feed so a TRIGGERED index
   can sync incrementally. (Page ids are 0-indexed, so add 1 to get human page numbers.)
5. **Create the Delta Sync index** with managed embeddings:
   `primary_key="chunk_id"`, `embedding_source_column="chunk_to_embed"`,
   `embedding_model_endpoint_name="databricks-gte-large-en"`,
   `pipeline_type="TRIGGERED"`. Wait until it reaches `ONLINE` / `ready=True`, then run a
   similarity query to confirm.

   A subtle but important choice: embed `chunk_to_embed`, not `chunk_to_retrieve`.
   `ai_prep_search` produces `chunk_to_embed` as the context-enriched text (it prepends
   document context such as the company name, fiscal year, and section heading), which is
   the column designed to be embedded and gives noticeably better retrieval; you still
   return `chunk_to_retrieve` (the clean text) to the LLM. This matches the PA2 pipeline.
   If some prose says to embed `chunk_to_retrieve`, treat that as a typo.

**The code (`rag/ingest.py`).** The parse-and-chunk half runs in a notebook; the
index-creation half uses the Vector Search SDK and works from anywhere with a token.

```python
def build_chunks_table(spark, volume_path=PDF_PATH, chunks_table=CHUNKS_TABLE) -> None:
    spark.sql(f"""
        CREATE OR REPLACE TABLE {chunks_table}
        TBLPROPERTIES (delta.enableChangeDataFeed = true) AS
        WITH parsed AS (
          SELECT ai_parse_document(content) AS doc
          FROM READ_FILES('{volume_path}', format => 'binaryFile')
        ),
        chunked AS (SELECT ai_prep_search(doc) AS prepped FROM parsed),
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
    """)

def create_index() -> None:
    from databricks.vector_search.client import VectorSearchClient
    s = get_settings()
    vsc = VectorSearchClient(disable_notice=True)
    # ensure a STANDARD endpoint exists, then:
    vsc.create_delta_sync_index(
        endpoint_name=s["vs_endpoint"],
        index_name=s["vs_index"],
        source_table_name=CHUNKS_TABLE,
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="chunk_to_embed",   # context-enriched text (embed this)
        embedding_model_endpoint_name=s["embeddings"],
    )
```

The retriever then requests the clean `chunk_to_retrieve` column alongside the results so
the LLM sees clean text even though the enriched `chunk_to_embed` is what was embedded:

```python
# rag/store.py asks Vector Search to also return chunk_to_retrieve + citation columns
columns=["chunk_to_retrieve", "chunk_id", "source", "page"]
# agent/rag_agent.py format_docs prefers metadata["chunk_to_retrieve"] for display
```

**Why it is written this way.** The `chunk_to_retrieve` column is what gets embedded and
searched; `chunk_to_embed` and the citation columns (`source`, `page`) ride along so the
RAG agent can build `[source: annual_report.pdf, p.4]` tags. Change Data Feed plus
`TRIGGERED` means you re-sync on demand rather than paying for continuous streaming.

**The result you should see.** For this report the pipeline produces about 7 chunks (the
report is short). A similarity query for "net revenue in fiscal year 2023" returns the
Financial Highlights chunk (page 4) and the CEO letter chunk (page 2), both of which
contain "16.91 trillion yen". That is enough for the RAG agent to answer and cite.

---

## Chapter 3. Part 1: the multi-agent app

We build the app bottom-up: the shared state, the prompts, small helpers, then each
node, then the graph that wires them together. Every node is produced by a factory
function (`make_planner(llm)`, `make_supervisor(llm)`, and so on) that closes over its
dependencies. That is the dependency-injection idea from Chapter 0 made concrete.

### 3.1 Task 1.1: the state schema

**Concept.** The state is the single object that flows through every node. Each node
reads what it needs and returns a partial update. One field, `messages`, is special: it
uses the `add_messages` reducer so updates *append* rather than overwrite, which makes it
the natural conversation channel and the endpoint's input/output.

**How to implement.** Define a `TypedDict` with exactly the fields the spec asks for.
Give `messages` the `Annotated[list, add_messages]` type; the rest are plain fields that
each node overwrites when it owns them.

**The code (`agent/state.py`).**

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AnalystState(TypedDict):
    messages: Annotated[list, add_messages]   # conversation; entry and exit channel
    plan: list[str]                           # ordered atomic steps from the planner
    current_step_index: int                   # which step is executing
    step_results: list[str]                   # results collected from finished steps
    next_agent: str                           # supervisor's routing decision
    final_answer: str                         # synthesized answer (mirrored to messages)
```

**Why it is written this way.** `messages` is the contract with the outside world;
`plan`, `current_step_index`, `step_results`, `next_agent`, and `final_answer` are
internal scratch space. Keeping the scratch fields off the `messages` channel keeps the
served response clean.

### 3.2 The prompts (single source of truth)

**Concept.** Behaviour lives in prompts. Keeping every prompt in one file
(`agent/prompts.py`) means you can tune the agent without touching node logic, and local
runs and the deployed model share identical instructions.

**How to implement.** Write one focused system prompt per node. Two of them
(`PLANNER_PROMPT`, `SUPERVISOR_PROMPT`) demand a machine-parseable output (a JSON array,
or one word) so downstream parsing is deterministic.

**The code (`agent/prompts.py`, abridged).**

```python
PLANNER_PROMPT = """You are the planning module of a financial Document Analyst.
Decompose the question into 2 to 5 ATOMIC steps. Each step is either RETRIEVAL (a fact
to look up) or COMPUTATION (arithmetic on numbers). Order steps so any value a
computation needs is retrieved first. Reference a needed value descriptively (e.g.
"apply 10% growth to the FY2023 net revenue found above"). Return ONLY a JSON array of
step strings."""

SUPERVISOR_PROMPT = """You route ONE step. Reply with EXACTLY ONE WORD: rag_agent (the
step needs a fact from the report) or mcp_tools (the step needs a calculation)."""

RAG_EXTRACT_PROMPT = """Extract the SPECIFIC fact the step asks for from the given
excerpts, and append its citation like [source: annual_report.pdf, p.4]. If it is not in
the excerpts, reply exactly: not found in documents."""

MCP_STEP_PROMPT = """Call EXACTLY ONE math tool with the correct numeric arguments to
carry out the step. Convert reported figures to plain numbers first. Never do the
arithmetic yourself."""

SYNTHESIZER_PROMPT = """Combine the step results into one clear, cited final answer.
Preserve citations, show computed figures with the arithmetic, and if a step returned
'not found in documents' say so plainly rather than inventing a number."""
```

### 3.3 Small helpers (message parsing, JSON parsing, running async safely)

**Concept.** Three chores recur: pulling text out of a message that might be a LangChain
object or an OpenAI-style dict, parsing a possibly-messy JSON array from the LLM, and
running an async coroutine from synchronous code. Isolating them keeps every node short
and makes them trivially testable.

**How to implement.** `agent/utils.py` provides `last_user_text(messages)`,
`parse_json_list(text)` (tolerant of code fences and prose), and `run_coro_sync(coro)`.
That last one is important: MCP tools are async, but LangGraph nodes and MLflow serving
are synchronous. `asyncio.run` works when no loop is active but raises inside a running
loop (like a Jupyter kernel). The helper detects a running loop and, if present, runs the
coroutine on a fresh loop in a worker thread.

**The code (`agent/utils.py`, key parts).**

```python
def run_coro_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)                 # no loop: the common case
    with ThreadPoolExecutor(max_workers=1) as pool:  # a loop is running: use a thread
        return pool.submit(lambda: asyncio.run(coro)).result()

def last_user_text(messages: list) -> str:
    for msg in reversed(messages or []):
        if message_role(msg) in {"user", "human"}:
            return message_text(msg).strip()
    return message_text(messages[-1]).strip() if messages else ""

def parse_json_list(text: str) -> list[str] | None:
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    for candidate in (cleaned, _extract_bracketed(cleaned)):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, list):
            steps = [str(s).strip() for s in parsed if str(s).strip()]
            if steps:
                return steps
    return None
```

### 3.4 Task 1.2: the planner node

**Concept.** The planner reads the user's question and produces an ordered list of 2 to 5
atomic steps. This "plan before execute" pattern makes the whole run auditable: you can
see the plan the model chose before any work happens.

**How to implement.** Ask the LLM with `PLANNER_PROMPT`, parse the JSON array robustly,
and always fall back gracefully: if the model returns something unparseable, treat the
whole question as a single step so the graph still makes progress. Cap at 5 steps to
bound the loop. Return `plan`, reset `current_step_index` to 0, and initialize
`step_results`.

**The code (`agent/planner.py`).**

```python
def make_planner(llm):
    def planner(state: AnalystState) -> dict:
        question = last_user_text(state.get("messages", []))
        response = llm.invoke([
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=f"User question:\n{question}"),
        ])
        plan = parse_json_list(getattr(response, "content", "") or "")
        if not plan:                                   # graceful fallback
            plan = [question] if question else ["Answer the user's question."]
        plan = plan[:5]                                # honour the 2-5 contract
        return {"plan": plan, "current_step_index": 0, "step_results": []}
    return planner
```

**Analysis insight (dependent steps).** Steps run sequentially and share the ordered
`step_results` list. A computation step never carries the raw number in its text; instead
the planner phrases it descriptively and the MCP node receives all prior results as
context, binding the concrete number into the tool call. The one real risk is an upstream
retrieval miss: if step 1 returns "not found in documents", the dependent computation has
nothing to use, and the synthesizer reports the gap honestly rather than fabricating a
value. Full replanning after every step would mostly add latency here, because these
queries decompose cleanly up front; a pragmatic compromise is to replan only when a step
fails.

### 3.5 Task 1.3: the supervisor node and the routing edge

**Concept.** The supervisor is the traffic controller. It looks at the current step and
decides who executes it, and it detects when the plan is finished. Routing must be robust:
even a noisy LLM answer should resolve to a valid destination.

**How to implement.** If `current_step_index >= len(plan)`, all steps are done, so route
to `synthesizer`. Otherwise classify the current step with a constrained one-word LLM
call, and back that with a deterministic keyword fallback (words like "growth", "percent",
"compute" imply a calculation). The conditional-edge function simply returns
`state["next_agent"]`, and the graph maps that string to the right node.

**The code (`agent/supervisor.py`).**

```python
RAG, MCP, SYNTH = "rag_agent", "mcp_tools", "synthesizer"
_CALC_HINTS = ("calculat", "compute", "growth", "cagr", "percent", "%", "ratio",
               "multiply", "divide", "compare", "convert", "project", "times", ...)

def make_supervisor(llm):
    def supervisor(state):
        plan, idx = state.get("plan", []), state.get("current_step_index", 0)
        if idx >= len(plan):
            return {"next_agent": SYNTH}                 # all steps done
        step = plan[idx]
        decision = (llm.invoke([SystemMessage(content=SUPERVISOR_PROMPT),
                                HumanMessage(content=f"Step to route:\n{step}")]
                    ).content or "").strip().lower()
        if MCP in decision or "tool" in decision:
            nxt = MCP
        elif RAG in decision or "retriev" in decision:
            nxt = RAG
        else:                                            # ambiguous: keyword fallback
            nxt = MCP if any(h in step.lower() for h in _CALC_HINTS) else RAG
        return {"next_agent": nxt}
    return supervisor

def route_from_supervisor(state) -> str:
    return state.get("next_agent", SYNTH)
```

**Analysis insight (misroute and vs ReAct).** A misroute produces an empty or wrong step
result; you detect it by watching for each specialist's failure signature ("not found in
documents" from RAG, "not computed" from MCP) and recover by re-routing the same step once
to the other specialist. Compared with a single ReAct agent that holds all tools, the
supervisor pattern costs more moving parts but gives each concern a focused prompt, typed
hand-offs, and step-by-step traceability. It earns its keep on genuinely multi-step,
mixed-modality queries (retrieval plus computation); for a one-shot factoid a ReAct agent
is simpler.

### 3.6 Task 1.4: the RAG agent and the retriever factory

**Concept.** For the current step the RAG agent retrieves the top-k chunks from Vector
Search, formats them with citations, asks the LLM to extract one grounded fact, and
appends it to `step_results`. It must handle empty retrieval by returning "not found in
documents" instead of hallucinating.

**How to implement (the retriever).** Put the retriever behind one factory,
`rag/store.py::get_retriever()`, so local runs, tests, and the deployed model all use the
exact same retrieval path. For a Delta Sync index with **managed embeddings** you must
NOT pass a `text_column` or an `embedding` object (the index already knows them); you only
request the metadata `columns` used for citations.

**The code (`rag/store.py`).**

```python
TEXT_COLUMN = "chunk_to_retrieve"
CITATION_COLUMNS = ["chunk_id", "source", "page"]

def get_vector_store():
    from databricks_langchain import DatabricksVectorSearch
    s = get_settings()
    if not s["vs_index"] or not s["vs_endpoint"]:
        raise OSError("VECTOR_SEARCH_INDEX / VECTOR_SEARCH_ENDPOINT are not set. ...")
    return DatabricksVectorSearch(               # managed embeddings: no text_column!
        endpoint=s["vs_endpoint"], index_name=s["vs_index"],
        columns=[TEXT_COLUMN, *CITATION_COLUMNS],
    )

def get_retriever(k: int = 4):
    return get_vector_store().as_retriever(search_kwargs={"k": k})
```

**How to implement (the node).** Inject the retriever and the LLM. Retrieve for the
current step, format the docs with `[source: file, p.N]` tags (Vector Search returns page
numbers as floats like `4.0`, so coerce to int), extract one cited fact, then advance the
step index.

**The code (`agent/rag_agent.py`, key parts).**

```python
def make_rag_agent(retriever, llm):
    def rag_agent(state):
        plan, idx = state.get("plan", []), state.get("current_step_index", 0)
        step = plan[idx] if idx < len(plan) else ""
        docs = _retrieve(retriever, step)                 # .invoke or .get_relevant_documents
        context = format_docs(docs)                       # each chunk + its [source, p.N]
        if not context:
            fact = "not found in documents"
        else:
            fact = (llm.invoke([SystemMessage(content=RAG_EXTRACT_PROMPT),
                                HumanMessage(content=f"Retrieval step:\n{step}\n\n"
                                             f"Retrieved excerpts:\n{context}")]
                     ).content or "").strip() or "not found in documents"
        result = f"[Step {idx + 1}] {step}\n-> {fact}"
        return {"step_results": state.get("step_results", []) + [result],
                "current_step_index": idx + 1}
    return rag_agent
```

**Analysis insight (per-step retrieval).** Retrieving for a single decomposed step
usually improves precision, because a tight query like "net revenue for FY2023" lands on
the right chunk instead of being pulled in several directions by a compound question. The
trade-off is lost cross-step context and more vector queries. For a vague step like "find
relevant financial data", the fix is a query-expansion pass that injects the concrete
entity, metric, and year before embedding, optionally with a small multi-query fan-out and
hybrid (semantic plus keyword) search.

### 3.7 Tasks 1.5 and 1.7: the MCP tool node and the full graph

**Concept.** The computation node lets the LLM pick exactly one math tool for the current
step, runs it, and records the exact result. The graph then wires planner, supervisor, the
two specialists, and the synthesizer into the loop.

**How to implement (loading tools).** There are three ways to get the tools, and the
project supports all three behind one interface:

- **stdio MCP** (`load_mcp_tools`): spawn `tools/mcp_server.py` as a subprocess. Used
  locally and in the notebook; this is the literal "connect the MCP server" requirement.
- **in-process** (`load_tools_in_process`): wrap the same underlying functions as
  `StructuredTool`s, no subprocess. This is the robust path for the serving container
  (Chapter 4 explains why).
- **remote HTTP** (`load_mcp_tools(mcp_url=...)`): connect to a hosted MCP service over
  streamable HTTP with a bearer token. This is Bonus C.

`load_bundled_tools()` picks the right one for deployment: remote if `MCP_SERVER_URL` is
set, otherwise in-process.

**How to implement (the node).** Bind the tools to the LLM, prompt it with the step plus
prior results, execute the returned tool call synchronously (via `run_coro_sync`),
normalize the content-block result to text, append it, and advance the index. If the model
returns no tool call, record a clear "not computed" marker so the loop still progresses.

**The code (`agent/graph.py`, key parts).**

```python
def load_mcp_tools(server_path=None, mcp_url=None, token=None):
    from langchain_mcp_adapters.client import MultiServerMCPClient
    mcp_url = mcp_url or os.environ.get("MCP_SERVER_URL") or None
    token = token or os.environ.get("DATABRICKS_TOKEN", "")
    if mcp_url:                                     # Bonus C: remote HTTP transport
        connection = {"url": f"{mcp_url.rstrip('/')}/mcp", "transport": "streamable_http",
                      "headers": {"Authorization": f"Bearer {token}"} if token else {}}
    else:                                           # Part 1/2 local default: stdio
        connection = {"command": sys.executable,
                      "args": [server_path or _default_server_path()], "transport": "stdio"}
    return run_coro_sync(MultiServerMCPClient({"analyst": connection}).get_tools())

def load_tools_in_process():                        # robust, no subprocess
    from langchain_core.tools import StructuredTool
    import tools.mcp_server as m
    fns = [m.calculate, m.percentage_change, m.growth_rate, m.compare_values, m.unit_convert]
    return [StructuredTool.from_function(fn) for fn in fns]

def make_mcp_node(tools, llm):
    llm_with_tools = llm.bind_tools(tools)
    by_name = {t.name: t for t in tools}
    def mcp_tools(state):
        plan, idx = state.get("plan", []), state.get("current_step_index", 0)
        step = plan[idx] if idx < len(plan) else ""
        prior = "\n".join(state.get("step_results", [])) or "(none yet)"
        resp = llm_with_tools.invoke([SystemMessage(content=MCP_STEP_PROMPT),
               HumanMessage(content=f"Computation step:\n{step}\n\nEarlier results:\n{prior}")])
        calls = getattr(resp, "tool_calls", None) or []
        if calls:
            computed = "; ".join(_tool_text(run_coro_sync(by_name[c["name"]].ainvoke(c.get("args", {}))))
                                 for c in calls)
        else:
            computed = (resp.content or "").strip() or "not computed (no tool call produced)"
        result = f"[Step {idx + 1}] {step}\n-> {computed}"
        return {"step_results": state.get("step_results", []) + [result],
                "current_step_index": idx + 1}
    return mcp_tools
```

**The code (assembling and compiling the graph).**

```python
def build_graph(llm=None, retriever=None, tools=None, mcp_url=None):
    if llm is None:       from config import get_chat_llm;  llm = get_chat_llm()
    if retriever is None: from rag.store import get_retriever; retriever = get_retriever()
    if tools is None:     tools = load_mcp_tools(mcp_url=mcp_url)

    builder = StateGraph(AnalystState)
    builder.add_node("planner", make_planner(llm))
    builder.add_node("supervisor", make_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(MCP, make_mcp_node(tools, llm))
    builder.add_node(SYNTH, make_synthesizer(llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges("supervisor", route_from_supervisor,
                                  {RAG: RAG, MCP: MCP, SYNTH: SYNTH})
    builder.add_edge(RAG, "supervisor")             # specialists loop back
    builder.add_edge(MCP, "supervisor")
    builder.add_edge(SYNTH, END)
    return builder.compile()
```

**Why the loop terminates.** Each specialist increments `current_step_index`, and the
supervisor routes to the synthesizer once the index passes the end of the plan. The plan is
capped at 5 steps, so the loop is bounded well under LangGraph's recursion limit.

### 3.8 Task 1.6: the synthesizer

**Concept.** The synthesizer turns the collected `step_results` into one coherent, cited
answer. Critically, it must write that answer to BOTH `final_answer` AND the `messages`
channel as an `AIMessage`. This is the serving contract from Chapter 1.5: the endpoint reads
the last message, so an answer that only lives in `final_answer` would serve as an empty
completion.

**The code (`agent/synthesizer.py`).**

```python
def make_synthesizer(llm):
    def synthesizer(state):
        question = last_user_text(state.get("messages", []))
        results = state.get("step_results", [])
        answer = ""
        if results:
            answer = (llm.invoke([SystemMessage(content=SYNTHESIZER_PROMPT),
                      HumanMessage(content=f"Original question:\n{question}\n\n"
                                   f"Step results:\n{chr(10).join(results)}\n\nWrite the final answer.")]
                     ).content or "").strip()
        if not answer:
            answer = "I could not determine an answer from the available document and tools."
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}  # BOTH channels
    return synthesizer
```

### 3.9 Running Part 1 (Task 1.7 notebook work)

In `pa4.ipynb` you: visualize the compiled graph (`graph.get_graph().draw_mermaid()` and
`draw_mermaid_png()`), then run three query types and a step trace:

```python
graph = build_graph()   # real LLM + VS retriever + MCP tools
graph.invoke({"messages": [{"role": "user", "content": "What was the net income in 2023?"}]})
graph.invoke({"messages": [{"role": "user", "content": "What is 15% of 2.4 billion?"}]})
graph.invoke({"messages": [{"role": "user",
    "content": "What was net revenue in 2023, and its value after 8% growth for 3 years?"}]})
for update in graph.stream({"messages": [{"role": "user", "content": combined}]}):
    print(update)   # watch planner -> supervisor -> rag_agent -> ... -> synthesizer
```

Expected: the combined query resolves to about 21.30 trillion yen (16.91 times 1.08 cubed),
with the revenue fact cited to the report. The math is exact because it comes from the MCP
tool, not the LLM.

---

## Chapter 4. Part 2: deployment on Databricks

You now take the exact graph from Part 1 and make it a live HTTP service. Nothing about
the graph changes; you only package it correctly for a container that has none of your
laptop's context.

### 4.1 Task 2.1: the model definition (models-from-code)

**Concept.** MLflow's models-from-code serializes your model as a Python file it executes
inside the container. The file must rebuild the graph from importable packages, validate
its configuration loudly, and end with `mlflow.models.set_model(graph)`.

**How to implement.** Import `build_graph`, `get_chat_llm`, `get_retriever`, and a tool
loader. Validate the required environment variables at import time so a misconfiguration
shows a clear message in the serving logs instead of a cryptic `DEPLOYMENT_FAILED`. Build
the graph with production clients. End with `set_model`.

**The code (`deployment/agent_model.py`).**

```python
import os, mlflow
from agent.graph import build_graph, load_bundled_tools
from config import get_chat_llm
from rag.store import get_retriever

_REQUIRED = ["DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_MODEL",
             "VECTOR_SEARCH_ENDPOINT", "VECTOR_SEARCH_INDEX"]
missing = [n for n in _REQUIRED if not os.environ.get(n)]
if missing:
    raise OSError(f"agent_model.py: missing required environment variables: {', '.join(missing)}. ...")

_llm = get_chat_llm()
_retriever = get_retriever(k=4)
_tools = load_bundled_tools()          # in-process tools (or remote MCP if MCP_SERVER_URL set)
graph = build_graph(llm=_llm, retriever=_retriever, tools=_tools)
mlflow.models.set_model(graph)         # tell MLflow what to serve
```

It must import cleanly: `python -c "import deployment.agent_model"`.

**Analysis insight (why self-contained; external index tradeoffs).** models-from-code
re-executes the file in a fresh container, so anything it references must be importable and
reachable there. A `localhost` database or an in-memory object built in your notebook
simply does not exist in the container, and the endpoint fails. Calling a managed Vector
Search index at inference time (rather than baking the corpus into the artifact) keeps the
artifact tiny and the corpus fresh (re-sync updates every endpoint with no re-deploy), at
the cost of a network round trip per query and a new external dependency to handle.

### 4.2 The debugging story: why the first deploy failed (and the fix)

This is the most instructive part of the whole assignment, so read it carefully.

**What happened.** The first deployed version (v1) went `DEPLOYMENT_FAILED` at the
`mlflow_parse` phase with `library_code_failure`. Locally everything worked, including
loading MCP tools over stdio.

**The cause.** Loading MCP tools by **spawning the stdio subprocess at model-load time** is
the single most fragile step in a serving container. The deployment guide warns about
exactly this: async plus subprocess handling inside MLflow's synchronous serving path is
brittle, and a passing local run does not prove it works in the container.

**How to diagnose it fast.** Do not wait ten minutes for a container build to fail. Load the
registered model locally the same way the container does, which runs the identical code path:

```python
import mlflow
mlflow.set_registry_uri("databricks-uc"); mlflow.set_tracking_uri("databricks")
m = mlflow.pyfunc.load_model("models:/<catalog>.<schema>.pa4_document_analyst/<version>")
print(m.predict({"messages": [{"role": "user", "content": "What was the net income in 2023?"}]}))
```

**The fix.** Because `@mcp.tool()` leaves the underlying functions callable, the serving
container can bind the **same** tool functions **in process** with no subprocess. The tool
code is identical; only the transport changes. Local runs and the notebook still use real
stdio MCP (satisfying Task 1.5), and Bonus C uses remote HTTP MCP. This is what
`load_bundled_tools()` chooses for deployment. Re-logged as v2, the endpoint reached READY.

The lesson the assignment is teaching: verify against the live endpoint, and treat the
in-container subprocess as guilty until proven innocent.

### 4.3 Tasks 2.2 and 2.3: log, register, and serve

**Concept.** Three calls: log the model to MLflow with `code_paths` and
`pip_requirements`, register a version in Unity Catalog, and create or update a Model
Serving endpoint. Credentials reach the container as **secret references**; the non-secret
Vector Search names go in as plaintext.

**How to implement (secrets first).** The container has no `.env`. Store the three
credentials once in a secret scope, then reference them by name in the endpoint config.

**The code (`deployment/deploy.py`, key parts).**

```python
PIP_REQUIREMENTS = ["mlflow>=2.16.0", "langgraph>=0.2.0", "langchain>=0.3.0",
    "langchain-core>=0.3.0", "langchain-openai>=0.2.0", "databricks-langchain>=0.1.0",
    "databricks-vectorsearch>=0.40", "databricks-sdk>=0.23.0", "langchain-mcp-adapters>=0.0.5",
    "mcp>=1.0.0", "openai>=1.40.0", "httpx>=0.27.0", "python-dotenv>=1.0.0"]

def log_and_register():
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")               # register into Unity Catalog
    mlflow.set_experiment(_experiment_path())
    with mlflow.start_run(run_name="pa4-document-analyst"):
        model_info = mlflow.langchain.log_model(
            lc_model=os.path.join(ROOT, "deployment", "agent_model.py"),
            name="agent",
            code_paths=[os.path.join(ROOT, p) for p in ("agent", "rag", "tools", "config.py")],
            pip_requirements=PIP_REQUIREMENTS,
            input_example={"messages": [{"role": "user", "content": "What was the revenue?"}]},
        )
    registered = mlflow.register_model(model_info.model_uri, UC_MODEL)
    print(f"Registered {UC_MODEL} version {registered.version}")
    return UC_MODEL, registered.version

def ensure_secrets():
    w, s = WorkspaceClient(), get_settings()
    if SECRET_SCOPE not in {sc.name for sc in (w.secrets.list_scopes() or [])}:
        w.secrets.create_scope(scope=SECRET_SCOPE)
    for key, val in [("DATABRICKS_HOST", s["host"]), ("DATABRICKS_TOKEN", s["token"]),
                     ("DATABRICKS_MODEL", s["model"])]:
        w.secrets.put_secret(scope=SECRET_SCOPE, key=key, string_value=val)

def create_or_update_endpoint(uc_name, version) -> str:
    w, s = WorkspaceClient(), get_settings()
    served = ServedEntityInput(
        entity_name=UC_MODEL, entity_version=version,
        workload_size="Small", scale_to_zero_enabled=True,
        environment_vars={
            "DATABRICKS_HOST":  f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_HOST}}}}",   # secret refs
            "DATABRICKS_TOKEN": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_TOKEN}}}}",
            "DATABRICKS_MODEL": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_MODEL}}}}",
            "VECTOR_SEARCH_ENDPOINT": s["vs_endpoint"],   # plaintext (not secrets)
            "VECTOR_SEARCH_INDEX":    s["vs_index"],
            "EMBEDDINGS_ENDPOINT":    s["embeddings"],
        })
    config = EndpointCoreConfigInput(name=ENDPOINT_NAME, served_entities=[served])
    if ENDPOINT_NAME in {e.name for e in w.serving_endpoints.list()}:
        w.serving_endpoints.update_config_and_wait(name=ENDPOINT_NAME, served_entities=config.served_entities)
    else:
        w.serving_endpoints.create_and_wait(name=ENDPOINT_NAME, config=config)
    return f"{s['host']}/serving-endpoints/{ENDPOINT_NAME}/invocations"
```

Run it: `uv run python deployment/deploy.py`. The two most common failures both come from
skipping something above: `ModuleNotFoundError: No module named 'agent'` means you forgot
`code_paths`; retrieval errors at inference mean you forgot the `VECTOR_SEARCH_*` env vars.

**Analysis insight (why the token; version transitions).** The endpoint's own identity
authenticates incoming callers, but inside the container the graph makes its own outgoing
calls (to the LLM, the index, the embeddings) and needs its own token for those, which is
why `DATABRICKS_TOKEN` is injected. When you deploy a new version to the same endpoint,
Databricks does a rolling, zero-downtime swap: it brings the new container up, waits for it
to pass health checks, shifts traffic, then tears the old one down; if the new version
fails to build, the old one keeps serving.

### 4.4 Task 2.4: test the deployed endpoint, and the messages-out contract

**Concept.** Prove the endpoint answers, then understand the exact response shape. Because
this is a models-from-code LangChain graph, MLflow serves it messages-in and messages-out:
the raw body is the graph state (a one-element list), not an OpenAI `choices` object.

**How to read it correctly.**

```python
# raw curl shows the state list; parse the last message:
def answer_from_state(data):
    if isinstance(data, list): data = data[0]
    return data["messages"][-1]["content"]

# OpenAI SDK: read the raw body (the object parser expects `choices`, which this endpoint
# does not emit), then parse the last message.
import openai, json
client = openai.OpenAI(api_key=TOKEN, base_url=f"{HOST}/serving-endpoints")
raw = client.chat.completions.with_raw_response.create(
    model="pa4-document-analyst",
    messages=[{"role": "user", "content": "What was the net income in 2023?"}])
print(answer_from_state(json.loads(raw.text)))
```

Also run the same three test queries against the endpoint, compare to local (they are
semantically identical; phrasing can differ slightly because the LLM is only
pseudo-deterministic at temperature 0), and measure cold-start versus warm latency (the
first call after scale-to-zero pays the container spin-up).

---

## Chapter 5. Part 3: the Python client SDK

**Concept.** A reusable client library so any application can call the deployed analyst
without re-learning the endpoint's quirks. It must authenticate, retry transient failures
sensibly, handle timeouts and errors cleanly, support streaming (with a graceful fallback),
and expose a health check.

**How to implement.** One class, `DocumentAnalystClient`, with a small typed error,
`AnalystClientError`. Key decisions:

- **Auth from the environment.** Read `DATABRICKS_HOST` and `DATABRICKS_TOKEN` when not
  passed explicitly.
- **Exponential backoff** on retryable statuses (429 rate limit, 503 scaling from zero, and
  transient 500/502/504), honoring a `Retry-After` header when present and capping the delay.
- **Timeouts** raise a clear `TimeoutError` that reports elapsed time and attempt count.
- **Response parsing** that handles the messages-out state list, the OpenAI `choices` shape,
  and an MLflow `predictions` wrapper, so the client is robust to whatever the endpoint
  returns.
- **Streaming that degrades gracefully.** A models-from-code endpoint often rejects
  streaming outright with a 400 ("this endpoint does not support streaming"); that is a valid
  outcome, so fall back to a single full answer rather than raising.
- **Health check** that returns True only when the endpoint state is READY.

**The code (`client/sdk.py`, key parts).**

```python
_RETRYABLE = {429, 500, 502, 503, 504}

class DocumentAnalystClient:
    def __init__(self, endpoint_name, host=None, token=None, timeout=120.0, max_retries=3):
        self.endpoint_name = endpoint_name
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout, self.max_retries = timeout, max_retries
        if not self.host or not self.token:
            raise AnalystClientError("Missing credentials: pass host/token or set env vars.")

    def _post(self, payload, *, stream=False):
        started = time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                resp = httpx.post(self._invocations_url, headers=self._headers(stream),
                                  json=payload, timeout=self.timeout)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt); continue
                raise TimeoutError(f"Request to '{self.endpoint_name}' timed out after "
                                   f"{time.monotonic()-started:.2f}s ...") from exc
            if resp.status_code in _RETRYABLE and attempt < self.max_retries:
                self._sleep_backoff(attempt, resp.headers.get("Retry-After")); continue
            if resp.status_code >= 400:
                raise self._to_error(resp)             # AnalystClientError(status, message, request_id)
            return resp

    def _sleep_backoff(self, attempt, retry_after=None):
        if retry_after:
            try: time.sleep(min(float(retry_after), 30.0)); return
            except (TypeError, ValueError): pass
        time.sleep(min(2.0 ** attempt, 16.0))          # 1s, 2s, 4s, ... capped

    @staticmethod
    def _extract_answer(data):
        if isinstance(data, list):                      # models-from-code state list
            data = data[0] if data else {}
        if not isinstance(data, dict): return str(data).strip()
        if data.get("choices"):                         # OpenAI shape
            return (data["choices"][0].get("message", {}).get("content") or "").strip()
        if data.get("messages"):                        # messages-out shape
            last = data["messages"][-1]
            return ((last.get("content") if isinstance(last, dict) else "") or "").strip()
        if "predictions" in data:                       # MLflow wrapper
            p = data["predictions"]; return str(p[0] if isinstance(p, list) else p).strip()
        return ""

    def ask(self, question) -> str:
        return self._extract_answer(self._post(self._payload(question)).json())

    def ask_streaming(self, question):                  # SSE with graceful fallback
        with httpx.stream("POST", self._invocations_url, headers=self._headers(stream=True),
                          json=self._payload(question, stream=True), timeout=self.timeout) as r:
            if r.status_code >= 400:
                r.read()
                if self._is_no_streaming(r):            # 400 "does not support streaming"
                    ans = self.ask(question)
                    if ans: yield ans
                    return
                raise self._to_error(r)
            if "text/event-stream" not in r.headers.get("content-type", ""):
                r.read(); ans = self._extract_answer(r.json())
                if ans: yield ans
                return
            for line in r.iter_lines():                 # parse data: ... SSE lines
                if line.startswith("data:"):
                    chunk = self._extract_stream_delta(json.loads(line[5:].strip()))
                    if chunk: yield chunk

    def health_check(self) -> bool:
        r = httpx.get(f"{self.host}/api/2.0/serving-endpoints/{self.endpoint_name}",
                      headers=self._headers(), timeout=30.0)
        return r.status_code == 200 and str((r.json().get("state") or {}).get("ready")).upper() == "READY"
```

**How to demonstrate it (Task 3.2).**

```python
client = DocumentAnalystClient("pa4-document-analyst")   # reads env for host/token
assert client.health_check() is True
print(client.ask("What was the net income in 2023?"))
for chunk in client.ask_streaming("Summarize FY2023 revenue and net income."):
    print(chunk)
# timeout: DocumentAnalystClient(ENDPOINT, timeout=0.001).ask(...) raises TimeoutError
# retry:   inject 503 responses and watch the 1s/2s/4s backoff before AnalystClientError
```

**Analysis insight.** Exponential backoff beats fixed intervals because 503 and 429 clear
after a short, unpredictable wait; a tight fixed retry becomes a retry storm on an
already-scaling endpoint, while a long fixed retry wastes time. Setting `max_retries` too
high in production turns a partial outage into self-inflicted load amplification and hides
failures, so keep it low (two or three) and pair with a circuit breaker. Choose
`ask_streaming()` when time-to-first-token matters (a chat UI rendering a long answer), and
plain `ask()` for short answers or programmatic callers that need the whole string.

---

## Chapter 6. Bonus A: CI/CD with GitHub Actions

**Concept.** A pipeline that runs automatically on every change: **lint** and **test**
always, and **deploy** only on `main` after lint and test pass. CI (continuous integration)
catches bugs early; CD (continuous deployment) ships once the gate is green.

**How to implement.** One workflow file, `.github/workflows/deploy.yml`, with two jobs. The
`deploy` job declares `needs: lint-and-test` (so it only runs if the gate passed) and an
`if:` guard that restricts it to `main` pushes. Credentials come from GitHub repo secrets,
never hardcoded. A `workflow_dispatch` trigger adds a manual "Run workflow" button.

A subtlety worth internalizing: if you scope the `push` trigger to `branches: [main]`, then
pushing a feature branch runs nothing. To make feature-branch pushes run lint and test (and
skip deploy via the `if:` guard), leave `push` unrestricted and let the guard do the gating.
A `concurrency` group prevents two runs for the same ref from overlapping (which would mean
two deploys racing on one endpoint), and `paths-ignore` skips CI on docs-only changes.

**The code (`.github/workflows/deploy.yml`).**

```yaml
name: deploy
on:
  push:
    paths-ignore: ["**.md", "*.ipynb", "data/**"]   # docs/notebook-only changes skip CI
  pull_request:
  workflow_dispatch:                                 # the manual trigger
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: false

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --extra dev
      - run: uv run ruff check agent/ client/          # lint
      - run: uv run pytest -q                          # offline smoke test

  deploy:
    needs: lint-and-test                               # only after the gate passes
    if: github.ref == 'refs/heads/main' && github.event_name != 'pull_request'
    runs-on: ubuntu-latest
    env:
      DATABRICKS_HOST: ${{ secrets.DATABRICKS_HOST }}
      DATABRICKS_TOKEN: ${{ secrets.DATABRICKS_TOKEN }}
      DATABRICKS_MODEL: databricks-meta-llama-3-3-70b-instruct
      VECTOR_SEARCH_ENDPOINT: cs4603_rag_endpoint
      VECTOR_SEARCH_INDEX: cs4603.default.pa4_analyst_index
      # ... plus EMBEDDINGS_ENDPOINT, UC_CATALOG, UC_SCHEMA, MODEL_NAME, SERVING_ENDPOINT_NAME, SECRET_SCOPE
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: uv run python deployment/deploy.py         # log -> register -> update endpoint
      - run: |                                          # print version + endpoint status
          uv run python - <<'PY'
          from databricks.sdk import WorkspaceClient; import os
          e = WorkspaceClient().serving_endpoints.get(os.environ["SERVING_ENDPOINT_NAME"])
          print(f"State: ready={e.state.ready}, config_update={e.state.config_update}")
          PY
```

**The offline smoke test that the gate runs (`tests/test_smoke.py`).** This is what makes
the pipeline meaningful. It builds the graph with fakes (a prompt-routing fake LLM, a fake
retriever, a fake tool) and asserts a combined query runs both specialists and lands the
answer on `messages[-1]`, all with no network. Dependency injection is what makes this
possible.

**How to actually run and test it.** Actions only run in a repo you own with your secrets.
Fork the assignment repo (a fork keeps `upstream` so you can still pull the professor's
updates), repoint `origin` to your fork, add `DATABRICKS_HOST` and `DATABRICKS_TOKEN` as repo
secrets, enable Actions on the fork, then:

```bash
git remote rename origin upstream
git remote add origin https://github.com/<you>/cs4603-pa4.git
git push -u origin main                                # runs lint -> test -> deploy
git checkout -b test-ci && git push -u origin test-ci  # runs lint+test, deploy SKIPPED
gh workflow run deploy.yml --ref test-ci               # manual trigger (workflow_dispatch)
```

The convincing evidence: the branch run shows `deploy: skipped`, and the main run shows
`deploy: success` with the printed model version and `ready=READY`.

**Analysis insight.** Deploy only from `main` because it is the reviewed source of truth;
feature branches may be broken and would clobber the one live endpoint. To prevent shipping
a worse model, add an evaluation gate between test and deploy: score the new model on a
held-out eval set with `mlflow.evaluate`, compare to the currently serving version's logged
metric, and fail the job if it regressed so `deploy` never runs.

---

## Chapter 7. Bonus B: deploy with the databricks-agents SDK

**Concept.** The manual Part 2 path taught you the internals. The `databricks-agents` SDK
collapses the final step into a single `agents.deploy(...)` call that provisions the serving
endpoint AND a Review App for human feedback, and handles auth for you (no secret scope
wiring for the deploy itself).

**The gotcha you must handle.** Agent Framework requires the served model's output to be a
**chat-shaped** response (`ChatCompletionResponse` or a `ChatAgentResponse`). Your Part 2
model returns the raw graph state, which `agents.deploy()` rejects with a schema error. The
fix is to wrap the same graph in an `mlflow.pyfunc.ChatAgent` (this is the PA4 counterpart of
the reference `agent_chat.py`) that returns a clean chat message.

**The code (`deployment/agent_model_chat.py`).**

```python
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentMessage, ChatAgentResponse
from agent.graph import build_graph, load_bundled_tools
from config import get_chat_llm
from rag.store import get_retriever

class DocumentAnalystChatAgent(ChatAgent):
    def __init__(self):
        self._graph = build_graph(llm=get_chat_llm(), retriever=get_retriever(k=4),
                                  tools=load_bundled_tools())
    def predict(self, messages, context=None, custom_inputs=None) -> ChatAgentResponse:
        state = self._graph.invoke({"messages": [{"role": m.role, "content": m.content}
                                                  for m in messages]})
        answer = state.get("final_answer") or (state["messages"][-1].content if state.get("messages") else "")
        return ChatAgentResponse(messages=[ChatAgentMessage(role="assistant", content=answer, id="1")])

AGENT = DocumentAnalystChatAgent()
mlflow.models.set_model(AGENT)
```

**The second gotcha.** `agents.deploy()` handles Databricks auth but does NOT know your
custom env vars (the LLM model name and the Vector Search index), so you must pass them
explicitly via `environment_vars`, or the container fails to load.

**The code (`deployment/deploy_agents.py`, key parts).**

```python
with mlflow.start_run():
    model_info = mlflow.pyfunc.log_model(
        python_model="deployment/agent_model_chat.py", name="agent",
        code_paths=["agent", "rag", "tools", "config.py"], pip_requirements=PIP_REQUIREMENTS,
        input_example={"messages": [{"role": "user", "content": "What was the net revenue in 2023?"}]})
registered = mlflow.register_model(model_info.model_uri, UC_CHAT_MODEL)
deployment = agents.deploy(
    model_name=UC_CHAT_MODEL, model_version=int(registered.version), scale_to_zero=True,
    environment_vars={   # secret refs for creds + plaintext VS names, same as Part 2
        "DATABRICKS_HOST":  "{{secrets/cs4603-deploy/DATABRICKS_HOST}}", ...,
        "VECTOR_SEARCH_ENDPOINT": s["vs_endpoint"], "VECTOR_SEARCH_INDEX": s["vs_index"]})
print(deployment.endpoint_name, deployment.review_app_url)
```

**The feedback loop (the Review App requirement).** The Review App collects human ratings
through its UI. The programmatic equivalent (`log_review_feedback`) queries the deployed
agent three times, attaches a thumbs-up plus a 1-to-5 rating and a comment to each trace with
`mlflow.log_feedback`, then reads them back to prove they are recorded in the experiment. One
practical detail: traces export asynchronously, so call `mlflow.flush_trace_async_logging()`
and retry the feedback write until the trace is queryable.

**Analysis insight.** `agents.deploy()` gives speed, a Review App, and managed auth; the
manual path gives fine-grained control over env vars, workload size, and secret references.
Use the SDK for the golden path and human review; use the manual path when you must control
the endpoint's exact shape. A concrete feedback loop: pull traces and ratings, triage the
thumbs-down cases by failure type, fix them (add missed passages to the corpus, tune the
prompts), promote them into the eval set, and let the eval gate confirm the fix before it
ships.

---

## Chapter 8. Bonus C: the standalone MCP server as a Databricks App

**Concept.** Stop bundling the tool server inside the model. Deploy `tools/mcp_server.py`
as its own long-lived HTTP service (a Databricks App) and have the agent connect to it
remotely. Now the tool service can be redeployed, scaled, and monitored independently of the
model, and shared across many agents.

**How to implement (the transport switch).** The provided server runs stdio (`mcp.run()`).
For a hosted service, run FastMCP with the streamable-HTTP transport instead, reusing the
same tool definitions. Set the port on the FastMCP settings directly, because environment
variables are read at import time (too late once `mcp` is already constructed).

**The code (`deployment/mcp_app/app.py`).**

```python
try:
    from tools.mcp_server import mcp          # repo layout
except ModuleNotFoundError:
    from mcp_server import mcp                 # flat App bundle

if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = int(os.environ.get("DATABRICKS_APP_PORT", "8000"))
    mcp.run(transport="streamable-http")
```

with an `app.yaml` describing the run command:

```yaml
command: ["python", "deployment/mcp_app/app.py"]
```

**How to implement (the agent side).** This is already built into `load_mcp_tools`: when
`MCP_SERVER_URL` is set it connects to `{url}/mcp` over `streamable_http` with a bearer
token; otherwise it falls back to the bundled stdio server. So pointing the deployed model at
the remote server is purely a matter of setting one env var.

**How to deploy and verify.** Create the App, upload the source to a workspace path, deploy,
and wait for it to reach RUNNING:

```bash
databricks apps create cs4603-mcp-tools
databricks sync . /Workspace/Users/<you>/cs4603-mcp-tools
databricks apps deploy cs4603-mcp-tools --source-code-path /Workspace/Users/<you>/cs4603-mcp-tools
databricks apps list          # should show the app RUNNING with an https URL
```

Then prove the agent answers a calculation query using the remote tool, and prove it fails
when you stop the App (the availability trade-off made visible).

**The authentication reality.** A Databricks App front door enforces OAuth: a plain personal
access token gets a 401. This is exactly the security boundary the analysis question asks
about. In production the serving endpoint reaches the App through its granted
service-principal OAuth (least privilege), not a shared PAT. The HTTP transport itself is
easy to prove locally by running the App on a port and connecting the graph to it, where the
same calculation (16.91 times 1.08 cubed) comes back as 21.3017.

**Analysis insight.** Moving the tools out gains independent scaling, deployment, and
observability, and shrinks the model artifact; it introduces new failure modes (network,
auth, latency, and a separate availability dependency). Secure it with identity, not a shared
secret: managed auth plus an invoke grant to only the serving endpoint's service principal.
Bundle the tools in the container when they are small, pure, single-consumer, and you want
the fewest failure modes; split them out when they are heavy, shared, or change on a
different cadence than the model.

---

## Chapter 9. The debugging playbook

These are the failures you will actually hit, and how to resolve each.

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'agent'` at endpoint startup | forgot `code_paths` | add `agent`, `rag`, `tools`, `config.py` to `code_paths` |
| Endpoint READY but returns empty answers | synthesizer only set `final_answer` | also append an `AIMessage` to `messages` |
| `DEPLOYMENT_FAILED`, `mlflow_parse`, `library_code_failure` | stdio MCP subprocess dies in the container | use in-process tools (`load_bundled_tools`) for serving |
| Retrieval errors at inference | `VECTOR_SEARCH_*` env vars missing on the endpoint | add them as plaintext `environment_vars` |
| `ValueError: ... Do not pass the text_column parameter` | passed `text_column` to a managed-embedding index | drop `text_column`; pass only `columns` |
| `agents.deploy()` schema error | graph output is not chat-shaped | wrap in an `mlflow.pyfunc.ChatAgent` |
| agents endpoint fails to load | `agents.deploy()` did not get your custom env vars | pass `environment_vars=` explicitly |
| `cannot be called from a running event loop` | `asyncio.run` inside a Jupyter/serving loop | use `run_coro_sync` (thread fallback) |
| Client `ask_streaming()` raises HTTP 400 | endpoint does not support streaming | fall back to one full answer (already handled) |
| OpenAI SDK `.choices` fails on the endpoint | models-from-code serves messages-out, not `choices` | read `state[0]["messages"][-1]["content"]` |
| Databricks App returns 401 to a PAT | Apps enforce OAuth at the front door | use service-principal OAuth; this is expected |
| App shows STOPPED | Apps auto-stop when idle | `databricks apps start cs4603-mcp-tools` |

**The golden debugging move for deployment:** do not wait for a ten-minute container build to
tell you it failed. Reproduce the container's model load locally with
`mlflow.pyfunc.load_model("models:/<uc-model>/<version>")` and `.predict(...)`. It runs the
identical code path and shows you the real traceback in seconds.

**The verification order before you deploy:**

1. `uv run python tools/mcp_server.py` starts (Task 0.2).
2. The Vector Search index is READY and a similarity query returns chunks (Task 0.3).
3. `python -c "import deployment.agent_model"` imports cleanly with your `.env` loaded.
4. The graph answers a combined query locally, and the answer is on `messages[-1]`.
5. The secret scope exists with all three secrets.
6. `code_paths` lists `agent`, `rag`, `tools`, `config.py`; `pip_requirements` includes
   `databricks-vectorsearch` and `langchain-mcp-adapters`.

---

## Chapter 10. Command and file cheat sheet

### Commands

```bash
uv sync --all-extras                       # install everything
uv run ruff check .                        # lint
uv run pytest -q                           # offline tests (graph smoke + client SDK)
uv run python tools/mcp_server.py          # start the stdio MCP server (Task 0.2)
uv run python deployment/deploy.py         # Part 2: log -> register -> serve
uv run python deployment/deploy_agents.py  # Bonus B: agents.deploy() + Review App
databricks apps list                       # Bonus C: see the standalone MCP App status
```

### File map (what lives where)

| File | Role | Chapter |
|---|---|---|
| `config.py` | env loading + `ChatOpenAI` factory (provided) | 2.1 |
| `agent/state.py` | `AnalystState` TypedDict | 3.1 |
| `agent/prompts.py` | all system prompts | 3.2 |
| `agent/utils.py` | message/JSON parsing, `run_coro_sync` | 3.3 |
| `agent/planner.py` | decompose query into steps | 3.4 |
| `agent/supervisor.py` | route each step; conditional edge | 3.5 |
| `rag/store.py` | Vector Search retriever factory | 3.6 |
| `agent/rag_agent.py` | retrieve + extract cited fact | 3.6 |
| `agent/graph.py` | MCP tools + `build_graph` | 3.7 |
| `agent/synthesizer.py` | combine results, write to `messages` | 3.8 |
| `rag/ingest.py` | parse + chunk + index the PDF | 2.3 |
| `tools/mcp_server.py` | five math tools over MCP (provided) | 2.2 |
| `deployment/agent_model.py` | models-from-code definition | 4.1 |
| `deployment/deploy.py` | log/register/serve + secrets | 4.3 |
| `deployment/agent_model_chat.py` | ChatAgent wrapper (Bonus B) | 7 |
| `deployment/deploy_agents.py` | `agents.deploy()` + feedback (Bonus B) | 7 |
| `deployment/mcp_app/app.py` + `app.yaml` | standalone MCP App (Bonus C) | 8 |
| `client/sdk.py` | `DocumentAnalystClient` | 5 |
| `tests/test_smoke.py`, `tests/test_client.py` | offline tests | 3.9, 5, 6 |
| `.github/workflows/deploy.yml` | CI/CD pipeline (Bonus A) | 6 |
| `pa4.ipynb` | runnable demonstration with all outputs | 3.9, 4.4, 5 |
| `Analysis.md` | the graded write-up and analysis answers | all |

### The one-paragraph recap

You built a LangGraph app where a planner decomposes a question, a supervisor routes each
step to either a Vector Search RAG agent or an MCP math tool, and a synthesizer writes one
cited answer to the `messages` channel. You packaged that graph with MLflow models-from-code
(shipping your packages via `code_paths` and binding tools in process to survive the
container), registered it in Unity Catalog, and served it on a scale-to-zero endpoint with
credentials injected as secret references. You wrote a client SDK with backoff, timeouts, a
streaming fallback, and a health check. Then you automated the whole thing with GitHub
Actions, deployed a chat-wrapped variant through `agents.deploy()` with a human-feedback
loop, and decoupled the tool server into a standalone Databricks App. Every design choice
traces back to one idea: inject dependencies so the same code runs locally, in tests, and in
the cloud.

*End of book.*






