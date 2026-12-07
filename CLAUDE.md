# CLAUDE.md

InsureCo: an insurance platform made of 9 FastAPI microservices, with a client role (customer portal) and an admin role (staff console). It includes an AI assistant built on a context-engineering layer and a harness-engineering layer. Python 3.12+, no build step for the UI.

## Commands

```powershell
pip install -r requirements.txt
python run_local.py --seed                          # start all 8 services + demo data (Ctrl+C stops)
python -m pytest tests -q                           # 108 tests; the e2e ones need the app running
python -m services.knowledge.evals                  # retrieval quality (hit@1/hit@5/MRR per search mode)
python -m pytest tests/test_harness.py -q           # offline only (evals, context, guardrails, pricing)
python -m services.assistant.harness.evals          # eval suite, offline (local model)
python -m services.assistant.harness.evals --model groq   # behavior evals live on Groq
python scripts/seed_demo.py                         # demo data into an already running stack
docker compose up -d --build                        # same stack in containers (gateway on :8000)
.\scripts\docker_images.ps1 -User <hub-user> [-Push]  # build one image per service, push to Docker Hub
.\scripts\docker_run.ps1 -User <hub-user> [-Stop]     # run the images with plain docker run
```

- Web UI: http://127.0.0.1:8000. Each service's Swagger UI: `http://127.0.0.1:<port>/docs`.
- Demo logins: `admin@insure.local` / `admin12345` (staff); `priya@example.com` and `daniel@example.com` / `password123` (customers).
- Reset data: stop the app first (SQLite files are locked while it runs), then `Remove-Item -Recurse -Force data`.
- On Windows, set `PYTHONIOENCODING=utf-8` when printing model replies; gpt-oss emits characters cp1252 can't print.

## Architecture

| Service | Port | Owns |
|---|---|---|
| gateway | 8000 | `/api/{service}/*` reverse proxy, per-IP rate limits, `/api/health`, static UI (`services/gateway/static`) |
| auth | 8001 | users (client/admin), PBKDF2 passwords, JWT issuing |
| customer | 8002 | customer profiles, KYC documents (upload, staff review) and KYC status, access log |
| policy | 8003 | products, rating engine (`pricing.py`), quotes, policies |
| claims | 8004 | claims, supporting documents (text extracted from PDFs), rule-based fraud score, review/decision workflow, audit events, access log |
| billing | 8005 | invoices, simulated payments, payouts |
| notification | 8006 | customer inbox + staff ops feed |
| assistant | 8007 | AI copilot (Ava for clients, Atlas for staff), AI claim assessment, AI KYC check, traces, evals |
| knowledge | 8008 | RAG: chunked policy wordings, help articles, staff guidelines; vector search (Qdrant + local embeddings) |

- `common/` is shared by every service: `config.py` (ports, URLs, loads `.env`), `security.py` (JWT, roles, FastAPI deps), `db.py` (SQLite helper), `http.py` (service-to-service calls, `notify()`), `app_factory.py` (health, request ids, logging), `access.py` (client field projection, access log), `documents.py` (upload text extraction), `prompt_guard.py` (prompt-injection scorer).
- **Database per service**: each service writes only `data/<service>.db`. Never read another service's tables; call its API and store ids.
- Cross-service writes are small sagas over HTTP: register → create customer (deleted on failure); bind quote → invoice → notifications; approve claim → payout (unique per claim). Notifications are best-effort and never fail the caller.

## Security rules (keep these when changing code)

- Roles live in the JWT: `client` (has a `cid` customer id), `admin`, `service` (5-minute token minted per call by `common.http.call`).
- **Every service enforces authorization itself.** Use the `require_*` dependencies, and `ensure_owner_or_staff()` for customer-owned records. Clients get **404** (not 403) for other customers' records.
- Endpoints that create records for other services (`POST /customers`, `/invoices`, `/payouts`, `/notifications`) are `require_service` only.
- When acting for a user, forward the user's token (`call(..., token=p.token)`) so the downstream service applies that user's permissions.
- Fields clients never receive are listed once in `HIDDEN_FROM_CLIENTS` (`common/access.py`) and applied with `project()`; add new internal fields there. Clients must never see `fraud_score`, `fraud_signals`, `assigned_to`, customer `segment`/`notes`, or `injection_risk`.
- Staff reads of customer-owned records call `record_access()` (customer and claims services). `x-caller` labels internal calls in that log; the gateway strips it from outside requests, so it is a label, not a permission.
- KYC: `verified` is refused unless an identity document and an address proof are accepted (`kyc_summary()` in the customer service). Keep that rule in the service, not only in the UI.

## AI assistant (`services/assistant/`)

**Context engineering, `context/`**: what the model sees each turn.
- `prompts.py`: static system prompt per role. Keep it free of dates, ids and user data so the `tools + system` prefix stays cacheable. Anything that varies goes in the user turn.
- `builder.py`: assembles the user turn as tagged sections: `<session> <user_state> <pending_actions> <retrieved_knowledge> <conversation> <user_message>`. The user-state snapshot is fetched in parallel with the user's token.
- `retrieval.py`: client of the knowledge service (`POST /search` with the user's token). If it fails, the turn continues and the manifest records `knowledge_error`.
- `memory.py`: last 8 turns verbatim plus a rolling extractive summary.
- `budget.py`: priority packing into `CONTEXT_TOKEN_BUDGET` (6000). The manifest is stored on the trace.

**Harness engineering, `harness/`**: what the model may do.
- `loop.py`: the agent loop.
  - Handles stop reasons, runs a step's tool calls in parallel, and keeps history append-only.
  - Limits: 8 steps, 12 tool calls, at most 2 identical calls, 250k input tokens per turn, 15 s per tool.
  - Degraded mode: switches to the local model when the API is down (not on 400/401/403/404).
  - Unbacked-action check: a reply that claims "I've queued…" without a tool call gets one nudge. If the model still claims it, the reply is replaced.
- `tools.py`: registry. A tool = pydantic args model (`extra="forbid"`) + roles + handler. **Any tool that changes data must be `mutating=True`.** The harness then queues a pending action that only the human can approve (`resolve_action`), and never runs it directly.
- `guardrails.py` (scorer in `common/prompt_guard.py`):
  - prompt validation: Unicode clean-up, PII redaction (Luhn-checked cards, national ids, tokens), injection score (look-alikes, leetspeak, spaced letters, base64, a few languages), delimiter-tag stripping. Score ≥ `BLOCK_AT` (0.8): the turn is blocked without a model call; ≥ `FLAG_AT` (0.4): flagged + system notice
  - untrusted data: tool output wrapped in `<tool_output>`, truncated, and marked when it reads like instructions; knowledge chunks that score are quarantined (`retrieval.py`)
  - record access: `filter_records()` drops other customers' records and internal fields from client tool results and the user-state snapshot; `loop.py` refuses client tool calls whose `policy_id`/`quote_id`/`invoice_id`/`claim_id` is not the user's (`_OWNED_ARGS`)
  - response validation: `response_issues()` gets one revision round (invented record numbers, promises to customers, system-prompt copies); `check_output()` then repairs what is left (look-alikes, PII, internal data for clients, unverified references and e-mails, promise sentences). Evidence = everything the model was given this turn except the model's own text and `<harness_check>` messages
- `model.py`: adapters that all return `anthropic.types.beta.BetaMessage`.
  - `AnthropicModel` (Claude)
  - `OpenAICompatibleModel` (Groq, default `openai/gpt-oss-120b`, and Azure OpenAI; translates messages, tools and stop reasons; retries Groq `tool_use_failed`)
  - `LocalModel` (offline keyword intents)
  - `ScriptedModel` (evals)
- `tracing.py`: per-turn trace (context manifest, model calls with usage, tool calls, flags), shown in the admin "AI ops" tab.
- `evals.py` + `scenarios/*.json`: `harness` scenarios use `ScriptedModel` (deterministic); `behavior` scenarios use the configured model. All run on `FixtureBackend` (`fixtures.py`), with no services needed.

**When you change the harness or context, add or adjust a scenario in `scenarios/core.json`** and run the eval suite. Harness behaviour should be proven with a scripted scenario, not only with a live model.

**AI KYC check, `kyc_check.py`** (`POST /customers/{id}/kyc/assess`, admin only): verify / reject / need_more_info from the customer's KYC documents.
- Advisory only; staff accept or reject documents and set the status in the customer service. Never add a path where the AI changes a KYC status.
- `document_checks()` (name, date of birth, expiry, address recency and match, instructions in the text) and `requirement_checks()` are computed in code; `enforce()` turns verify into need_more_info when any check fails. Document numbers are masked (`mask_document_numbers`) before the prompt.
- Reuses `ask_structured()` from `adjudication.py`. Offline tests in `tests/test_kyc.py`.

**AI claim assessment, `adjudication.py`** (`POST /claims/{id}/assess`, admin only): recommends approve / reject / refer from five areas (personal info, policy, medical documents, claims history, accident reports).
- Advisory only; the adjuster decides in the claims service. Never add a path where the AI records a decision or payout.
- `rule_checks()` are facts computed in code; `enforce()` turns an approve into refer when any check fails. Keep new hard rules there, not only in the prompt. A document or claim description that scores as an injection fails a check.
- Claim documents are untrusted input: keep the tag stripping and PII redaction in `_doc_block()`.
- Offline tests in `tests/test_adjudication.py` (ScriptedModel + FixtureBackend). Change them with the code.

## Knowledge service (`services/knowledge/`)

- Source documents: `corpus/<collection>/*.md`, collections `policy_wordings`, `help_articles`, `guidelines` (front matter `audience: all|admin`, `product_code`). Staff documents (`POST /documents`) are written to the blob store first, as `knowledge/<collection>/<doc_id>.md`; `POST /sync` indexes files added or removed directly in storage. Blob documents with an unknown audience become `admin` (fail closed). SQLite (`documents` table) holds the indexed text; vectors are derived and can always be rebuilt.
- Chunks are clauses: `### 2.1 …` under `## 2. …`. Keep that heading structure in new documents so citations stay precise.
- **Access filters are built in `access_filter(role)` from the JWT only.** Never accept a filter, audience or customer id from the request body or the model. Clients get `policy_wordings` + `help_articles` with `audience=all` only.
- Swappable parts: `make_embedder()` in `embeddings.py` (fastembed | azure_openai | ollama | hash), `make_store()` in `vectorstores.py` (qdrant | memory), `make_blob_store()` in `blobstores.py` (local | azure). A new provider is a class with the same members plus one branch there. The engine re-embeds automatically when `embedder.name`/`dim` changes.
- Qdrant embedded mode cannot reuse a collection name with a different vector size; `QdrantStore.reset()` therefore creates a fresh collection name per rebuild. Keep that.
- `SEARCH_MODE` defaults to `vector` because it measured best (README has the numbers). Change it only with `python -m services.knowledge.evals` results to back it.
- Assistant evals use the real engine in-process with `HashEmbedder` + `MemoryStore` in keyword mode (`harness/fixtures.py`), so they need no download.
- First start downloads the embedding model (~70 MB) into `data/models`; `/search` returns 503 until `/stats` shows `ready`.

## Configuration (`.env`, git-ignored; template in `.env.example`)

- `ASSISTANT_PROVIDER`:
  - `groq`: needs `GROQ_API_KEY`; model from `GROQ_MODEL`
  - `anthropic`: needs `ANTHROPIC_API_KEY`; model from `ASSISTANT_MODEL`
  - `local`: offline model, no key
  - `azure`: needs `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_CHAT_DEPLOYMENT` (via `OpenAICompatibleModel` with an `AsyncAzureOpenAI` client)
  - `auto`: Claude, else Azure OpenAI, else Groq, else offline
  - A selected provider with missing settings logs an error and falls back to the offline model.
- `ASSISTANT_EFFORT`: `low` | `medium` | `high`.
- Azure settings are read by `common/azure.py` (shared by assistant and knowledge). Knowledge: `EMBEDDING_PROVIDER=azure_openai` + `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`; `BLOB_STORE=azure` + `AZURE_STORAGE_CONNECTION_STRING`. Azure adapters are tested offline in `tests/test_azure.py` (mock HTTP transport, fake container).
- `.env` is loaded by `common/config.py` (does not override real env vars; empty values ignored), by `run_local.py`, and by Docker Compose (for `${...}` values only: never `env_file`, so each container gets only the keys listed for it). `.dockerignore` keeps `.env` out of every image.
- **Never commit `.env` or print API keys.**

## Conventions

- New service: `services/<name>/main.py` using `create_app()` from `common.app_factory`, its own `Database(...)` schema, a port in `common/config.py` `SERVICE_PORTS`, `ROUTABLE` in the gateway, `ORDER` in `run_local.py`, a `services/<name>/Dockerfile` (copy one and change name/port/requirements), an entry in `docker-compose.yml` with its own volume, and the name in `scripts/docker_images.ps1` and `scripts/docker_run.ps1`.
- Dependencies: `requirements/base.txt` for every image; `assistant.txt` and `knowledge.txt` add the heavy packages for those two. `requirements.txt` (local dev) includes them all.
- Validate request bodies with pydantic models; raise `HTTPException` with a clear message.
- Money is a plain number with two decimals; no currency is stored.
- UI pages are vanilla JS in `services/gateway/static/` and call the API only through `api()` in `common.js`.

## Known gaps (deliberate for a training project)

- SQLite instead of a managed database.
- Synchronous HTTP instead of a message broker and outbox.
- The bind saga has no rollback if billing fails.
- HS256 with a shared secret.
- In-memory rate limits.
- Simulated payments.
- Knowledge indexing events from other services (product changes, claims) and phases 2–3 of the RAG design (similar claims, document evidence) are not built yet.
