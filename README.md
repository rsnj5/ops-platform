# AI Operations Assistant

An AI assistant for internal operations: it answers policy questions from internal documents **with source citations** (RAG over PostgreSQL + pgvector), and files, tracks and explains service requests through **LangGraph tool calling**. Nothing the AI proposes runs without **human approval**, every endpoint and tool is gated by **role-based access control**, and every step lands in a **hash-chained audit log**.

**Stack:** Python, FastAPI, LangGraph, Claude (Anthropic SDK), PostgreSQL, pgvector, Redis, React (Vite + TypeScript).

```
 upload ──> extract (md/txt/pdf) ──> chunk (section-aware, overlap) ──> embed ──> pgvector (HNSW, cosine)
                                                                                     │
 user ──> /api/chat ──> LangGraph: plan ⇄ tools ─────────────────────────────────────┤ search_policies
                              │            ├─ create_service_request ──> request ──> AI recommendation
                              │            ├─ get_request_status                       │
                              │            └─ list_my_requests                         ▼
                              └─> answer + [n] citations          approver (human) ──> execute ──> audit
```

## Run

```bash
cp .env.example .env              # optional: add ANTHROPIC_API_KEY / VOYAGE_API_KEY
docker compose up --build         # UI :8080, API :8000 (docs at /docs)
# ports taken? API_PORT=8100 WEB_PORT=8180 docker compose up --build
```

Sample policies in `docs/sample/` are indexed on first start. Use the identity switcher in the sidebar to act as `employee`, `approver` or `admin`.

**Without any API key** everything still works offline: a deterministic rule planner drives the same LangGraph graph, answers are extractive (top sentences, cited), and embeddings are local hashing-trick vectors. Set `ANTHROPIC_API_KEY` to use Claude for planning, answer generation and request analysis; set `EMBEDDING_PROVIDER=voyage` + `VOYAGE_API_KEY` for neural embeddings (delete and re-upload documents after switching; vectors from different models are never compared).

**If the Claude API goes down at runtime**, each AI component falls back to its rule-based version for that call (chat planner → rule planner, answers → extractive, request analysis → rule agent), and the reply says it was answered in limited mode (`degraded: true` in the JSON). A circuit breaker skips the API for `LLM_BREAKER_COOLDOWN_SECONDS` after `LLM_BREAKER_FAILURES` consecutive failures, so users don't wait on timeouts; calls time out after `LLM_TIMEOUT_SECONDS`. Fallbacks show up in the `ops_ai_fallbacks_total` metric. The embedding service has no local fallback (stored vectors come from that model): `/api/ask` returns 503 and chat reports the search as unavailable while other tools keep working.

### Local development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                                   # 62 tests, SQLite, no network
.venv/bin/uvicorn app.main:app --reload               # API on :8000 (SQLite by default)
cd web && npm install && npm run dev                  # UI on :5173, proxies /api to :8000
```

## Features

### RAG with citations (`app/rag/`)
- **Ingestion:** Markdown/text/PDF (per page) → section-aware chunking that tracks markdown headings, packs paragraphs to `CHUNK_SIZE`, and carries `CHUNK_OVERLAP` characters across chunk boundaries (never across sections). Duplicate uploads are rejected by content hash.
- **Embeddings:** pluggable (`hash` local / `voyage`). Each chunk is embedded with its document title and section for context.
- **Retrieval:** pgvector `<=>` cosine distance with an HNSW index (`HNSW_EF_SEARCH`, default 400, trades speed for recall); a pure-Python fallback keeps tests on SQLite.
- **Answers:** Claude answers only from the numbered sources and cites them as `[n]`; the API returns every retrieved chunk flagged `cited: true/false`, with title, section, page and score. Source text is treated as untrusted input. Citation numbers that match no retrieved source (e.g. `[7]` with 3 sources) are removed from the answer and reported in `invalid_citations` and the audit log.
- **Document-level access control:** each document has an `access_level`; retrieval only searches documents the caller's role may see.

### Agent with tool calling (`app/agent/graph.py`, `app/agent/tools.py`)
LangGraph `StateGraph`: `plan → tools → plan …` until the planner answers or the step budget (`AGENT_MAX_STEPS`) is spent.

| Tool | What it does |
|---|---|
| `search_policies` | Semantic search over the knowledge base; returns numbered sources to cite |
| `create_service_request` | Files a request and gets an AI recommendation. **Never executes**: it waits for an approver |
| `get_request_status` | Status, proposed action and execution result (own requests only, unless approver) |
| `list_my_requests` | The caller's recent requests |

Guardrails: tools run with the *caller's* identity and re-check RBAC; strict JSON schemas plus pydantic validation on every call; unknown tools and bad arguments come back to the model as `is_error` tool results; at most one request filed per message; refusals and truncated tool calls are handled; conversations are private to their owner.

### Human-in-the-loop, RBAC, audit
- **Approval workflow:** request → AI recommendation (validated against the operations registry in `app/operations.py`) → approver decision → backend execution (Redis lock against double execution, retryable failures). Requesters can never approve their own requests.
- **RBAC (`app/rbac.py`):** endpoints and tools check permissions, not role names.

  | Role | Permissions |
  |---|---|
  | employee | chat, docs:read, requests:create, requests:read_own |
  | approver | + requests:read_all, requests:decide, requests:execute, audit:read, stats:read |
  | admin | + docs:write, docs:delete |
- **Audit log:** append-only and hash-chained (`/api/audit/verify` detects tampering). Records request lifecycle events plus `assistant_turn`, `assistant_tool_call`, `rag_query`, `document_ingested` and `document_deleted`.

## API

| Method | Path | Permission |
|---|---|---|
| GET | `/api/me` | any |
| POST | `/api/chat` `{message, conversation_id?}` | chat |
| GET | `/api/conversations`, `/api/conversations/{id}` | chat (owner only) |
| POST | `/api/ask` `{question}` | docs:read |
| GET | `/api/documents`, `/api/documents/{id}` | docs:read |
| POST | `/api/documents` (multipart: `file`, `title?`, `access_level?`) | docs:write |
| DELETE | `/api/documents/{id}` | docs:delete |
| POST | `/api/requests` | requests:create |
| GET | `/api/requests`, `/api/requests/{id}` | own, or requests:read_all |
| POST | `/api/requests/{id}/decision` | requests:decide |
| POST | `/api/requests/{id}/retry-execution` | requests:execute |
| GET | `/api/audit`, `/api/audit/verify` | audit:read |
| GET | `/api/stats` | stats:read |

## Benchmarks

Scripts are in `benchmarks/`. The last two start throwaway Docker containers and never touch the project's database. Results below are from one laptop; timings and the "before" counts vary between runs.

**Retrieval accuracy** (`retrieval_accuracy.py`): 41 labelled questions over the 5 sample documents (20 chunks), default hash embedder. It matches words, so paraphrased questions often miss; run it with `EMBEDDING_PROVIDER=voyage` to compare a neural embedder.

| Questions | Recall@1 | Recall@5 |
|---|---|---|
| Direct wording (21) | 90% | 100% |
| Paraphrased (20) | 25% | 35% |
| All (41) | 59% | 68% |

**Vector search at scale** (`hnsw_search.py`): 20,000 synthetic chunks, access-filtered, compared with exact search.

| Search | p50 | p95 | Recall@5 vs exact |
|---|---|---|---|
| Exact, no index | 45 ms | 48 ms | 100% |
| HNSW, `ef_search` 40 (pgvector default) | 6 ms | 9 ms | 68% |
| HNSW, `ef_search` 400 (this app) | 12 ms | 13 ms | 98% |

**Simultaneous approvals** (`approval_race.py --compare-ref 927b825`): 100 requests, 20 approvers each, before and after the race fix.

| | Before | After |
|---|---|---|
| Executions (should be 100) | 272 | 100 |
| Requests executed more than once | 98 | 0 |

## Production notes
- **Auth is a demo:** identity comes from `X-User`/`X-Role` headers. Replace `get_actor` with OIDC/JWT verification and take the role from a verified claim.
- Use Alembic instead of `create_all`; operation handlers in `app/operations.py` are stubs to swap for real internal API calls.
- The Claude calls enable server-side refusal fallbacks (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`).
