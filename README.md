# Enterprise AI Operations Platform

Employee request -> validation -> AI recommendation (tool calling) -> **human approval** -> backend execution -> hash-chained audit log -> metrics.

## Run
    cp .env.example .env
    docker compose up --build        # API on :8000, docs at /docs
    docker compose run --rm api pytest -q

## Try it
    curl -X POST localhost:8000/api/requests -H 'X-User: alice' -H 'Content-Type: application/json' \
      -d '{"title":"Reset my password","description":"Locked out, reset password for user: alice"}'
    curl -X POST localhost:8000/api/requests/1/decision -H 'X-User: bob' -H 'X-Role: approver' \
      -H 'Content-Type: application/json' -d '{"approve":true,"comment":"ok"}'

## Design decisions
- The agent can only *recommend*. Operations live in a registry (`app/operations.py`); output is validated against it.
- Agent output and request text are treated as untrusted (prompt-injection safe by construction: no tool executes anything).
- Separation of duties: requesters can't approve their own requests.
- Audit log is append-only and hash-chained; `/api/audit/verify` detects tampering.
- Redis lock prevents double execution; failures are recorded and retryable.
