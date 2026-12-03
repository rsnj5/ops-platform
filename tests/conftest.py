import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from app import db as database
from app.agent.rule_agent import RuleAgent
from app.locks import MemoryLock
from app.main import app, get_agent, get_lock


@pytest.fixture
def client():
    database.configure("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    database.init_schema()
    app.dependency_overrides[get_agent] = lambda: RuleAgent()
    lock = MemoryLock()
    app.dependency_overrides[get_lock] = lambda: lock
    with TestClient(app) as c:   # startup keeps the test engine (already configured)
        yield c
    app.dependency_overrides.clear()


def hdr(user, role="employee"):
    return {"X-User": user, "X-Role": role}


ALICE, BOB = hdr("alice"), hdr("bob", "approver")
NEW = {"title": "Reset my password", "description": "I am locked out, please reset password for user: alice"}
