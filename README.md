# InsureCo: microservices insurance platform with an AI copilot

An insurance platform built from 9 FastAPI microservices. It has a **customer portal** for the client model and a **staff console** for the admin model. Its AI assistant runs on Claude, with separate **context-engineering** and **harness-engineering** layers.

```
                     ┌──────────────────────────── browser ────────────────────────────┐
                     │  /client  customer portal          /admin  staff console        │
                     └───────────────────────────────┬─────────────────────────────────┘
                                                     │ /api/{service}/...
                                   ┌─────────────────▼─────────────────┐
                                   │ gateway :8000  proxy, rate limits,│
                                   │ aggregated health, static UI      │
                                   └─┬──────┬──────┬──────┬──────┬───┬─┘
        ┌────────────────────────────┘      │      │      │      │   └───────────────────────┐
┌───────▼──────┐ ┌──────────────┐ ┌─────────▼────┐ ┌───▼──────────┐ ┌▼─────────────┐ ┌────────▼────────────┐
│ auth :8001   │ │ customer     │ │ policy :8003 │ │ claims :8004 │ │ billing :8005│ │ assistant :8007     │
│ users, roles,│ │ :8002        │ │ products,    │ │ FNOL, fraud  │ │ invoices,    │ │ context/  harness/  │
│ JWT          │ │ profiles,KYC │ │ rating,quotes│ │ scoring,     │ │ payments,    │ │ Claude Opus 5.5     │
│              │ │              │ │ policies     │ │ adjudication │ │ payouts      │ │ (or offline model)  │
└──────┬───────┘ └──────────────┘ └──────┬───────┘ └──────┬───────┘ └──────────────┘ └─────────────────────┘
       │ register → create customer      │ bind → invoice  │ approve → payout
       └────────── all services ─────────┴──── notify ────►  notification :8006 (client inbox, ops feed)
```

Each service owns its own SQLite database (database-per-service). Services talk to each other over HTTP. A call either forwards the **end user's JWT**, so the downstream service enforces that user's permissions, or uses a short-lived **service token**.

## Quick start

**Local (no Docker):**
```bash
pip install -r requirements.txt
python run_local.py --seed        # starts all 8 services + loads demo data
```
**Docker Compose:**
```bash
cp .env.example .env              # optionally add ANTHROPIC_API_KEY
docker compose up --build
python scripts/seed_demo.py       # demo data
```
Open http://127.0.0.1:8000.

| Login | Password | Lands in |
|---|---|---|
| admin@insure.local | admin12345 | Staff console |
| priya@example.com | password123 | Customer portal (seeded) |
| daniel@example.com | password123 | Customer portal (has a high-fraud-score claim) |

**Choose the AI provider** in `.env` (copy `.env.example`; the file is git-ignored and read by `run_local.py`, every service and Docker Compose):

| `ASSISTANT_PROVIDER` | Needs | Model setting |
|---|---|---|
| `groq` | `GROQ_API_KEY` | `GROQ_MODEL` (default `openai/gpt-oss-120b`) |
| `anthropic` | `ANTHROPIC_API_KEY` | `ASSISTANT_MODEL` (default `claude-opus-5-5`) |
| `local` | nothing | deterministic offline intent model |
| `azure` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | `AZURE_OPENAI_CHAT_DEPLOYMENT` (your deployment name) |
| `auto` (default) | | Claude, else Azure OpenAI, else Groq, else offline (first one configured) |

Every provider drives the *same* harness, tools, approvals, guardrails and tracing. Groq and Azure OpenAI are reached through its OpenAI-compatible API by `OpenAICompatibleModel`, which translates messages, tool calls and stop reasons to the harness's internal format. `ASSISTANT_EFFORT` sets reasoning depth (`low` | `medium` | `high`).

## Client vs admin

| Client (customer) | Admin (staff) |
|---|---|
| Register, manage profile | Book-of-business dashboard, ops feed |
| Browse products, get explainable quotes, buy policies | Claims queue with fraud scores, review, approve/reject (auto payout after deductible) |
| Pay invoices, see payouts | Customers and KYC, all policies, billing |
| File and track claims (fraud score hidden) | Product catalog: launch, retire, reprice |
| Inbox notifications | Staff accounts, activate/deactivate users |
| **Ava**, the customer AI assistant | **Atlas**, the staff AI copilot, plus the **AI ops** tab (traces, metrics, evals) |

Authorization is enforced in every service, not just the UI. Clients can only reach their own records; when they try someone else's they get a 404. Service-only endpoints reject user tokens.

## Knowledge service: RAG (`services/knowledge/`, port 8008)

Retrieval-augmented generation over 10 documents (76 chunks): full policy wordings for the 5 products (sample text, not real contracts), help articles, and staff-only guidelines.

| Piece | File | What it does |
|---|---|---|
| Chunking | `chunking.py` | One chunk per clause (`### 2.1 …`) with its section heading, so answers cite e.g. `HOME-PLUS § 2. Flood > 2.1 Flood and ingress of water` |
| Embeddings (swappable) | `embeddings.py` | `EMBEDDING_PROVIDER` = `fastembed` (local `BAAI/bge-small-en-v1.5`, default) · `azure_openai` · `ollama` · `hash` (offline tests) |
| Document storage (swappable) | `blobstores.py` | `BLOB_STORE` = `local` (`data/blobs`, default) · `azure` (Azure Blob Storage). Staff documents are stored as `knowledge/<collection>/<doc_id>.md` |
| Vector store (swappable) | `vectorstores.py` | `VECTOR_STORE` = `qdrant` (embedded on disk, or a server via `QDRANT_URL`) · `memory` (tests) |
| Search | `engine.py`, `bm25.py` | `SEARCH_MODE` = `vector` (default) · `hybrid` (BM25 + vector, weighted reciprocal rank fusion) · `keyword` |
| Access control | `engine.py` `access_filter()` | Filters come only from the caller's JWT role: clients can never search `guidelines`, even by asking for that collection |
| Index lifecycle | `engine.py` | Source documents live in SQLite; vectors are rebuilt automatically when the embedding model changes; only changed documents re-embed on restart |
| Retrieval eval | `evals.py`, `eval_questions.json` | 32 labelled questions; reports hit@1, hit@5 and MRR for each search mode |

```bash
python -m services.knowledge.evals                    # measure retrieval quality (exit code gates CI)
python -m services.knowledge.evals --provider hash    # offline, no model download
```

Measured on the current corpus with `bge-small-en-v1.5` (32 questions):

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| keyword (BM25) | 0.44 | 0.56 | 0.48 |
| **vector (default)** | **0.69** | **0.88** | **0.76** |
| hybrid (tuned) | 0.44 | 0.81 | 0.56 |

Hybrid search was the design's assumption, but vector search measured better on this corpus, so it is the default. A multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`) scored lower (hit@5 0.81) and did not improve the Hindi-English questions. Re-run the eval whenever the corpus or model changes.

**Azure (built in, off by default).** Fill in the Azure lines in `.env` (see `.env.example`), then:

| To use | Set | Needs |
|---|---|---|
| Azure OpenAI for chat | `ASSISTANT_PROVIDER=azure` | endpoint, key, `AZURE_OPENAI_CHAT_DEPLOYMENT`; `AZURE_OPENAI_REASONING=true` only for o-series / gpt-5 deployments |
| Azure OpenAI for embeddings | `EMBEDDING_PROVIDER=azure_openai` | endpoint, key, `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` (optional `AZURE_OPENAI_EMBEDDING_DIMENSIONS`) |
| Azure Blob Storage for documents | `BLOB_STORE=azure` | `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_STORAGE_CONTAINER` (created if missing) |

Changing the embedder re-embeds everything on the next start; run `python -m services.knowledge.evals --provider azure_openai` to check quality held. With blob storage, documents added in the console are written to the container, and files uploaded straight into `knowledge/<collection>/<doc_id>.md` (portal, Storage Explorer, azcopy) are indexed by **Sync from storage** in the Knowledge tab (`POST /knowledge/sync`) or on restart. Existing console-added documents are copied into the blob store once. Azure AI Search as the vector store is not built yet; Qdrant stays the store.

Staff can view index status, try searches, and add or delete documents in the console's **Knowledge (RAG)** tab.

## Context engineering (`services/assistant/context/`)

Each turn, the assistant rebuilds exactly what the model should see:

| Piece | File | What it does |
|---|---|---|
| Static, role-specific system prompts | `prompts.py` | No dates or ids, so `tools + system` stay byte-identical and **prompt-cached** |
| Live user-state snapshot | `builder.py` | Fetches policies, open claims and invoices (clients) or the queue and KPIs (staff) in parallel at turn start, so simple questions need no tool calls |
| Knowledge retrieval (RAG) | `retrieval.py` → knowledge service | Searches policy wordings, help articles and staff guidelines with the **user's own token**, so staff-only documents never enter a client's context |
| Conversation memory | `memory.py` | Last 8 turns verbatim plus a rolling summary of older turns, so long chats keep a bounded context cost. Approved and rejected actions are written back as events |
| Token budgeting | `budget.py` | Sections are packed by priority into a budget. Each one is included, capped, truncated or dropped, and the decision is recorded in a **context manifest** |
| Trust boundaries | `prompts.py`, `guardrails.py` | Data sections are tagged and declared non-instructional. User text can't forge the delimiter tags |

## Harness engineering (`services/assistant/harness/`)

| Concern | Where |
|---|---|
| Agent loop: stop reasons `tool_use` / `end_turn` / `max_tokens` / `refusal`, append-only history, parallel tool results returned in one message | `loop.py` |
| Role-scoped tool registry; pydantic schemas used both for the API and for server-side validation | `tools.py` |
| **Human-in-the-loop**: every state-changing tool (pay, bind, file claim, cancel, decide claim) becomes a pending action that only the human can approve. Execution re-checks authorization with the human's token, and actions can't be replayed | `loop.py`, `main.py` |
| Limits: steps, tool calls, duplicate-call detection, per-turn token budget, per-tool timeout | `HarnessLimits` |
| Guardrails: PII redaction (Luhn-checked cards, national ids, tokens) before the model and logs see it; injection detection that sends a mid-conversation **system** notice; output filter so internal fraud data never reaches customers | `guardrails.py` |
| Resilience: SDK retries, then **degraded mode** (switches to the local model if the API is down); refusal fallbacks via the server-side `fallbacks` parameter | `model.py`, `loop.py` |
| Tracing: context manifest, every model call (usage incl. cache reads, latency), every tool call, every guardrail flag | `tracing.py`, admin **AI ops** tab |
| **Eval suite**: 12 scripted-model scenarios test the harness deterministically; 4 behavior scenarios run on the real model. All run against fixtures, with no services needed | `evals.py`, `scenarios/core.json` |

```bash
python -m services.assistant.harness.evals                    # offline, deterministic
python -m services.assistant.harness.evals --model groq       # behavior evals live on Groq
python -m services.assistant.harness.evals --model anthropic  # behavior evals on Claude (billed)
```

## Tests

```bash
pytest tests/test_harness.py   # offline: all eval scenarios + context/guardrail/pricing units
pytest tests/test_e2e.py       # needs the stack running: authz, sagas, payouts, assistant approvals
```

## Layout

```
common/                 shared: config, JWT/roles, sqlite, service HTTP client, app factory
services/<name>/main.py one FastAPI app per microservice
services/assistant/     context/ (context engineering) + harness/ (harness engineering)
services/gateway/static customer portal, staff console, shared JS/CSS
scripts/seed_demo.py    demo data through the public API
run_local.py            local multi-process runner
docker-compose.yml      one image, 9 containers, shared volume for per-service DBs
```

## Production notes

This is a reference implementation. Before going live:
- Replace the default `JWT_SECRET` and admin password.
- Move from SQLite to managed databases.
- Replace synchronous notifications with a message broker (outbox pattern).
- Use a real payment gateway.
- Put TLS and a shared rate-limit store (e.g. Redis) in front of the gateway.
