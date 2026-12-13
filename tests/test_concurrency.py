"""Two approvers acting on the same request at the same moment.

Each "approver" is a separate DB session that loaded the request before the other one
saved, which is exactly what two simultaneous HTTP requests look like."""
import pytest
from sqlalchemy import func, select

from app import db as database, services
from app.agent.rule_agent import RuleAgent
from app.locks import MemoryLock
from app.models import Execution, Request, Status


def _analyzed_request() -> int:
    with database.SessionLocal() as db:
        req = services.submit(db, "alice", "Reset my password", "Please reset the password for user: alice")
        return services.analyze(db, req, RuleAgent()).id


def _executions(request_id: int) -> int:
    with database.SessionLocal() as db:
        return db.scalar(select(func.count()).select_from(Execution).where(Execution.request_id == request_id))


def test_simultaneous_approvals_execute_once(client):
    rid = _analyzed_request()
    lock = MemoryLock()
    first, second = database.SessionLocal(), database.SessionLocal()
    req_a, req_b = first.get(Request, rid), second.get(Request, rid)   # both see ANALYZED
    assert req_a.status == req_b.status == Status.ANALYZED

    assert services.decide(first, req_a, "bob", True, "", lock).status == Status.EXECUTED
    with pytest.raises(services.WorkflowError) as exc:
        services.decide(second, req_b, "carol", True, "", lock)    # loaded before bob saved

    assert exc.value.status_code == 409
    assert _executions(rid) == 1
    with database.SessionLocal() as db:
        assert db.get(Request, rid).status == Status.EXECUTED     # not overwritten back to APPROVED
    first.close(); second.close()


def test_approve_and_reject_race_keeps_first_decision(client):
    rid = _analyzed_request()
    lock = MemoryLock()
    first, second = database.SessionLocal(), database.SessionLocal()
    req_a, req_b = first.get(Request, rid), second.get(Request, rid)

    assert services.decide(first, req_a, "bob", False, "no", lock).status == Status.REJECTED
    with pytest.raises(services.WorkflowError):
        services.decide(second, req_b, "carol", True, "", lock)

    assert _executions(rid) == 0
    first.close(); second.close()


def test_simultaneous_retries_execute_once(client):
    rid = _analyzed_request()
    lock = MemoryLock()
    with database.SessionLocal() as db:   # put it in APPROVED without executing
        db.get(Request, rid).status = Status.APPROVED
        db.commit()
    first, second = database.SessionLocal(), database.SessionLocal()
    req_a, req_b = first.get(Request, rid), second.get(Request, rid)   # both see APPROVED

    assert services.execute(first, req_a, "bob", lock).status == Status.EXECUTED
    with pytest.raises(services.WorkflowError) as exc:
        services.execute(second, req_b, "carol", lock)

    assert exc.value.status_code == 409
    assert _executions(rid) == 1
    first.close(); second.close()
