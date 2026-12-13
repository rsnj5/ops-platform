import time
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import set_committed_value
from app import audit, metrics
from app.agent.base import Agent
from app.locks import Lock, held
from app.logging import log
from app.models import Execution, Recommendation, Request, Status, utcnow
from app.operations import OPERATIONS


class WorkflowError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code, self.message = status_code, message


def _transition(db: Session, req: Request, allowed_from: tuple[str, ...], to: str) -> None:
    """Move `req` to status `to`, only if its status *in the database* is still one of
    `allowed_from`.

    This is one conditional UPDATE, so the check and the change happen together. If someone
    else changed the request after we loaded it (two approvers clicking at once), no row
    matches and we refuse with 409 instead of acting on a stale copy."""
    result = db.execute(
        update(Request)
        .where(Request.id == req.id, Request.status.in_(allowed_from))
        .values(status=to)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        db.refresh(req)
        raise WorkflowError(409, f"request {req.id} was already handled by someone else (now {req.status})")
    set_committed_value(req, "status", to)   # keep the loaded object in step without a second UPDATE


def submit(db: Session, requester: str, title: str, description: str, via: str = "api", **context) -> Request:
    req = Request(requester=requester, title=title, description=description)
    db.add(req)
    db.flush()
    audit.record(db, requester, "request_submitted", req.id, title=title, via=via, **context)
    db.commit()
    metrics.REQUESTS.inc()
    log.info("request_submitted", request_id=req.id, requester=requester)
    return req


def analyze(db: Session, req: Request, agent: Agent, actor: str = "system") -> Request:
    if req.status not in (Status.SUBMITTED, Status.ANALYSIS_FAILED):
        raise WorkflowError(409, f"cannot analyze a request in status {req.status}")
    start = time.perf_counter()
    try:
        p = agent.recommend(req.title, req.description)
        op = OPERATIONS.get(p.action)
        if op is None:
            raise ValueError(f"agent proposed unknown action {p.action!r}")
        params = op.params_model.model_validate(p.params).model_dump()
        if p.risk not in ("low", "medium", "high"):
            raise ValueError(f"invalid risk {p.risk!r}")
    except Exception as exc:  # agent output is untrusted: any failure => ANALYSIS_FAILED
        req.status = Status.ANALYSIS_FAILED
        audit.record(db, actor, "analysis_failed", req.id, error=str(exc)[:500])
        db.commit()
        metrics.ANALYSES.labels("failed").inc()
        log.warning("analysis_failed", request_id=req.id, error=str(exc))
        return req
    finally:
        metrics.ANALYSIS_SECONDS.observe(time.perf_counter() - start)

    if req.recommendation:
        db.delete(req.recommendation)
        db.flush()
    req.recommendation = Recommendation(
        action=p.action, params=params, rationale=p.rationale, risk=p.risk, model=p.model
    )
    req.status = Status.ANALYZED
    audit.record(db, actor, "analysis_completed", req.id, action=p.action, params=params, risk=p.risk, model=p.model)
    db.commit()
    metrics.ANALYSES.labels("ok").inc()
    log.info("analysis_completed", request_id=req.id, action=p.action, risk=p.risk)
    return req


def decide(db: Session, req: Request, approver: str, approve: bool, comment: str, lock: Lock) -> Request:
    if req.status != Status.ANALYZED:
        raise WorkflowError(409, f"cannot decide a request in status {req.status}")
    if approver == req.requester:
        raise WorkflowError(403, "separation of duties: requesters cannot approve their own request")
    _transition(db, req, (Status.ANALYZED,), Status.APPROVED if approve else Status.REJECTED)
    audit.record(db, approver, "request_approved" if approve else "request_rejected", req.id, comment=comment)
    db.commit()
    metrics.DECISIONS.labels("approved" if approve else "rejected").inc()
    log.info("decision", request_id=req.id, approver=approver, approve=approve)
    if approve:
        return execute(db, req, approver, lock)
    return req


def execute(db: Session, req: Request, actor: str, lock: Lock) -> Request:
    if req.status not in (Status.APPROVED, Status.EXECUTION_FAILED):
        raise WorkflowError(409, f"cannot execute a request in status {req.status}")
    rec = req.recommendation
    op = OPERATIONS[rec.action]
    with held(lock, f"exec:{req.id}") as got:
        if not got:
            raise WorkflowError(409, "execution already in progress")
        # Re-read the status now that we hold the lock: another caller may have executed it
        # between our earlier check and taking the lock (the lock is released after commit).
        db.refresh(req)
        if req.status not in (Status.APPROVED, Status.EXECUTION_FAILED):
            raise WorkflowError(409, f"request {req.id} was already handled by someone else (now {req.status})")
        ex = Execution(request_id=req.id, operation=op.name, status="RUNNING")
        db.add(ex)
        db.flush()
        audit.record(db, actor, "execution_started", req.id, operation=op.name, params=rec.params)
        start = time.perf_counter()
        try:
            ex.result = op.handler(op.params_model.model_validate(rec.params))
            ex.status, req.status = "SUCCEEDED", Status.EXECUTED
            outcome, event, extra = "ok", "execution_succeeded", {"result": ex.result}
        except Exception as exc:
            ex.status, ex.error, req.status = "FAILED", str(exc)[:1000], Status.EXECUTION_FAILED
            outcome, event, extra = "failed", "execution_failed", {"error": ex.error}
        ex.finished_at = utcnow()
        audit.record(db, actor, event, req.id, operation=op.name, **extra)
        db.commit()
        metrics.EXECUTION_SECONDS.observe(time.perf_counter() - start)
        metrics.EXECUTIONS.labels(op.name, outcome).inc()
        log.info(event, request_id=req.id, operation=op.name)
    return req


def stats(db: Session) -> dict:
    by_status = dict(db.execute(select(Request.status, func.count()).group_by(Request.status)).all())
    ex_rows = db.execute(select(Execution.status, func.count()).group_by(Execution.status)).all()
    ex = dict(ex_rows)
    done = ex.get("SUCCEEDED", 0) + ex.get("FAILED", 0)
    durations = [
        (e.finished_at - e.started_at).total_seconds() * 1000
        for e in db.execute(select(Execution).where(Execution.finished_at.is_not(None))).scalars()
    ]
    recent_errors = db.execute(
        select(Execution).where(Execution.status == "FAILED").order_by(Execution.id.desc()).limit(5)
    ).scalars().all()
    return {
        "requests_by_status": by_status,
        "pending_approval": by_status.get(Status.ANALYZED, 0),
        "executions": {"succeeded": ex.get("SUCCEEDED", 0), "failed": ex.get("FAILED", 0),
                       "success_rate": (ex.get("SUCCEEDED", 0) / done) if done else None,
                       "avg_duration_ms": (sum(durations) / len(durations)) if durations else None},
        "recent_errors": [{"request_id": e.request_id, "operation": e.operation, "error": e.error} for e in recent_errors],
    }
