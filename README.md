# AI Operations Assistant

One chat interface for a company's internal operations. It answers policy questions from internal documents **with source citations**, and turns requests like "reset my password" into service requests that a **human must approve** before anything runs.

**Stack:** Python, FastAPI, LangGraph, Claude, PostgreSQL + pgvector, Redis, React, TypeScript, Docker

![An answer with numbered citations and the source passages behind them](docs/screenshots/assistant.png)

## Features

- **Cited answers (RAG):** documents are chunked, embedded and searched with pgvector. Citations that match no source are removed.
- **Tool-calling agent:** a LangGraph agent searches policies, files requests and checks their status. It can never execute an operation itself.
- **Human approval:** the AI recommends an action from a fixed list, and an approver decides. Nobody can approve their own request.
- **Access control:** employee, approver and admin roles. Restricted documents are filtered out in the search query, before the AI sees them.
- **Tamper-evident audit log:** every step is recorded in a SHA-256 hash chain that can be verified.
- **Works without the AI:** if the Claude API is down or no key is set, rule-based fallbacks take over.

## Screenshots

**1. An employee asks for a password reset, and the agent files a request**

![The assistant files a service request and says nothing has been executed](docs/screenshots/file-request.png)

**2. An approver reviews the recommendation**

![A request with its recommended action, risk level and approve or reject buttons](docs/screenshots/approval.png)

**3. Every step is in the audit log**

![The audit log with its hash chain verified](docs/screenshots/audit.png)

Screenshots show the offline mode, with no API key.

## How it works

```
documents ─> chunk ─> embed ─> pgvector
                                  │
user ─> chat ─> LangGraph agent ──┼─> search policies ─> answer with citations
                                  │
                                  └─> file request ─> AI recommendation ─> human approval ─> execute
```

## Run it

```bash
cp .env.example .env
docker compose up --build
```

Open http://localhost:8080 (API docs: http://localhost:8000/docs). Sample policies load on first start. Switch between employee, approver and admin in the sidebar.

No API keys are needed. Optionally, set these in `.env`:

- `ANTHROPIC_API_KEY`: use Claude for chat, answers and request analysis.
- `EMBEDDING_PROVIDER=voyage` and `VOYAGE_API_KEY`: use neural embeddings. Re-upload documents after switching.

Run the tests (62, offline):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
```

## Benchmarks

| What was measured | Result |
|---|---|
| Finding the right policy section, 41 labelled questions over 5 sample documents | 68% Recall@5 (100% direct wording, 35% paraphrased) |
| HNSW search over 20,000 synthetic chunks, tuned from `ef_search` 40 to 400 | recall against exact search 68% → 97%, p95 under 25 ms |
| 100 requests with 20 simultaneous approvers each, before and after the race fix | 272 → 100 executions, none repeated |

The default embedder matches words rather than meaning, which is why paraphrased questions score low. Timings are from one laptop. Scripts are in [`benchmarks/`](benchmarks/).

## Limitations

- Sign-in is a demo: the user and role come from request headers. Production needs SSO.
- The operations (password reset, access grant and so on) are simulated, not connected to real systems.
