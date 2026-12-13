import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from app import db as database
from app.agent.graph import RulePlanner
from app.agent.rule_agent import RuleAgent
from app.locks import MemoryLock
from app.main import app, get_agent, get_answerer, get_embedder, get_llm_breaker, get_lock, get_planner
from app.rag.answer import ExtractiveAnswerer
from app.rag.embeddings import HashEmbedder
from app.resilience import CircuitBreaker


@pytest.fixture
def client():
    database.configure("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    database.init_schema()
    app.dependency_overrides[get_agent] = lambda: RuleAgent()
    app.dependency_overrides[get_planner] = lambda: RulePlanner()
    app.dependency_overrides[get_answerer] = lambda: ExtractiveAnswerer()
    emb = HashEmbedder(256)
    app.dependency_overrides[get_embedder] = lambda: emb
    lock = MemoryLock()
    app.dependency_overrides[get_lock] = lambda: lock
    breaker = CircuitBreaker("anthropic")   # fresh per test: no state leaks between tests
    app.dependency_overrides[get_llm_breaker] = lambda: breaker
    with TestClient(app) as c:   # startup keeps the test engine (already configured)
        yield c
    app.dependency_overrides.clear()


def hdr(user, role="employee"):
    return {"X-User": user, "X-Role": role}


ALICE, BOB, ADA = hdr("alice"), hdr("bob", "approver"), hdr("ada", "admin")
NEW = {"title": "Reset my password", "description": "I am locked out, please reset password for user: alice"}


def upload(client, name, text, headers=ADA, **form):
    return client.post("/api/documents", headers=headers, files={"file": (name, text.encode(), "text/markdown")},
                       data=form)


@pytest.fixture
def seeded(client):
    from pathlib import Path
    for p in sorted(Path("docs/sample").glob("*.md")):
        assert upload(client, p.name, p.read_text()).status_code == 201
    return client
