import pytest
from app.agent.base import Proposal
from app.main import app, get_agent
from app import operations
from tests.conftest import ALICE, BOB, NEW


def test_happy_path_end_to_end(client):
    r = client.post("/api/requests", json=NEW, headers=ALICE)
    assert r.status_code == 201 and r.json()["status"] == "ANALYZED"
    assert r.json()["recommendation"]["action"] == "reset_password"
    rid = r.json()["id"]

    d = client.post(f"/api/requests/{rid}/decision", json={"approve": True, "comment": "ok"}, headers=BOB)
    assert d.json()["status"] == "EXECUTED"

    detail = client.get(f"/api/requests/{rid}", headers=ALICE).json()
    events = [a["event"] for a in detail["audit"]]
    assert events == ["request_submitted", "analysis_completed", "request_approved",
                      "execution_started", "execution_succeeded"]


def test_validation_rejects_short_input(client):
    assert client.post("/api/requests", json={"title": "x", "description": "short"}, headers=ALICE).status_code == 422


def test_only_approvers_can_decide(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    r = client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=ALICE)
    assert r.status_code == 403


def test_separation_of_duties(client):
    approver_as_requester = {"X-User": "bob", "X-Role": "approver"}
    rid = client.post("/api/requests", json=NEW, headers=approver_as_requester).json()["id"]
    r = client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=approver_as_requester)
    assert r.status_code == 403


def test_rejection_does_not_execute(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    d = client.post(f"/api/requests/{rid}/decision", json={"approve": False}, headers=BOB).json()
    assert d["status"] == "REJECTED" and d["executions"] == []


def test_cannot_decide_twice(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB)
    again = client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB)
    assert again.status_code == 409


def test_employees_cannot_see_others_requests(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    assert client.get(f"/api/requests/{rid}", headers={"X-User": "eve"}).status_code == 403


class BadAgent:
    def __init__(self, proposal): self.proposal = proposal
    def recommend(self, t, d): return self.proposal


@pytest.mark.parametrize("proposal", [
    Proposal("drop_database", {}, "lol", "low", "evil"),                       # unknown action
    Proposal("increase_quota", {"team": "a", "resource": "b", "amount": 10**9}, "x", "low", "m"),  # bad params
    Proposal("reset_password", {"user": "a"}, "x", "catastrophic", "m"),        # bad risk
])
def test_invalid_agent_output_never_reaches_approval(client, proposal):
    app.dependency_overrides[get_agent] = lambda: BadAgent(proposal)
    r = client.post("/api/requests", json=NEW, headers=ALICE).json()
    assert r["status"] == "ANALYSIS_FAILED" and r["recommendation"] is None


def test_agent_exception_is_contained(client):
    class Boom:
        def recommend(self, t, d): raise RuntimeError("LLM down")
    app.dependency_overrides[get_agent] = lambda: Boom()
    r = client.post("/api/requests", json=NEW, headers=ALICE)
    assert r.status_code == 201 and r.json()["status"] == "ANALYSIS_FAILED"
    app.dependency_overrides[get_agent] = lambda: __import__("app.agent.rule_agent", fromlist=["x"]).RuleAgent()
    retry = client.post(f"/api/requests/{r.json()['id']}/analyze", headers=ALICE)
    assert retry.json()["status"] == "ANALYZED"


def test_execution_failure_is_recorded_and_retryable(client, monkeypatch):
    calls = {"n": 0}
    def flaky(p):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("downstream 503")
        return {"ok": True}
    op = operations.OPERATIONS["reset_password"]
    monkeypatch.setitem(operations.OPERATIONS, "reset_password",
                        operations.Operation(op.name, op.description, op.params_model, flaky, op.base_risk))

    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    d = client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB).json()
    assert d["status"] == "EXECUTION_FAILED" and "503" in d["executions"][0]["error"]
    assert "503" in client.get("/api/stats", headers=BOB).json()["recent_errors"][0]["error"]

    retry = client.post(f"/api/requests/{rid}/retry-execution", headers=BOB).json()
    assert retry["status"] == "EXECUTED" and len(retry["executions"]) == 2


def test_audit_chain_verifies_and_detects_tampering(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB)
    assert client.get("/api/audit/verify", headers=BOB).json()["valid"] is True

    from app import db as database
    from app.models import AuditLog
    s = database.SessionLocal()
    row = s.get(AuditLog, 2)
    row.actor = "mallory"
    s.commit(); s.close()
    res = client.get("/api/audit/verify", headers=BOB).json()
    assert res["valid"] is False and res["broken_at"] == 2


def test_stats_and_metrics(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB)
    s = client.get("/api/stats", headers=BOB).json()
    assert s["executions"]["succeeded"] == 1 and s["executions"]["success_rate"] == 1.0
    assert "ops_executions_total" in client.get("/metrics").text
