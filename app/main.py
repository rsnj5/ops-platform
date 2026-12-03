from dataclasses import dataclass
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select
from sqlalchemy.orm import Session
from app import audit, db as database, services
from app.agent.base import Agent
from app.agent.llm_agent import LLMAgent
from app.agent.rule_agent import RuleAgent
from app.config import get_settings
from app.locks import Lock, MemoryLock, RedisLock
from app.logging import configure_logging
from app.models import AuditLog, Request
from app.schemas import AuditOut, DecisionIn, RequestCreate, RequestDetail, RequestOut

settings = get_settings()
configure_logging(settings.log_level)

_state: dict = {}


def get_agent() -> Agent:
    if "agent" not in _state:
        _state["agent"] = (LLMAgent(settings.anthropic_api_key, settings.llm_model)
                           if settings.anthropic_api_key else RuleAgent())
    return _state["agent"]


def get_lock() -> Lock:
    if "lock" not in _state:
        _state["lock"] = RedisLock(settings.redis_url) if settings.redis_url else MemoryLock()
    return _state["lock"]


@dataclass
class Actor:
    name: str
    role: str


def get_actor(x_user: str = Header(...), x_role: str = Header("employee")) -> Actor:
    """DEMO AUTH via headers. Replace with SSO/JWT (OIDC) before anything real."""
    return Actor(x_user, x_role)


def require_approver(actor: Actor = Depends(get_actor)) -> Actor:
    if actor.role != "approver":
        raise HTTPException(403, "approver role required")
    return actor


app = FastAPI(title="Enterprise AI Operations Platform")


@app.on_event("startup")
def _startup():
    if database.engine is None:
        database.configure(settings.database_url)
    database.init_schema()


@app.exception_handler(services.WorkflowError)
def _workflow_error(_, exc: services.WorkflowError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


def _load(db: Session, request_id: int, actor: Actor) -> Request:
    req = db.get(Request, request_id)
    if not req:
        raise HTTPException(404, "request not found")
    if actor.role != "approver" and req.requester != actor.name:
        raise HTTPException(403, "not your request")
    return req


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/api/requests", response_model=RequestOut, status_code=201)
def create_request(body: RequestCreate, actor: Actor = Depends(get_actor),
                   db: Session = Depends(database.get_db), agent: Agent = Depends(get_agent)):
    req = services.submit(db, actor.name, body.title, body.description)
    return services.analyze(db, req, agent)


@app.get("/api/requests", response_model=list[RequestOut])
def list_requests(status: str | None = None, actor: Actor = Depends(get_actor),
                  db: Session = Depends(database.get_db)):
    q = select(Request).order_by(Request.id.desc()).limit(200)
    if actor.role != "approver":
        q = q.where(Request.requester == actor.name)
    if status:
        q = q.where(Request.status == status)
    return db.execute(q).scalars().all()


@app.get("/api/requests/{request_id}", response_model=RequestDetail)
def get_request(request_id: int, actor: Actor = Depends(get_actor), db: Session = Depends(database.get_db)):
    req = _load(db, request_id, actor)
    trail = db.execute(select(AuditLog).where(AuditLog.request_id == request_id).order_by(AuditLog.id)).scalars().all()
    out = RequestDetail.model_validate(req)
    out.audit = [AuditOut.model_validate(a) for a in trail]
    return out


@app.post("/api/requests/{request_id}/analyze", response_model=RequestOut)
def retry_analysis(request_id: int, actor: Actor = Depends(get_actor),
                   db: Session = Depends(database.get_db), agent: Agent = Depends(get_agent)):
    return services.analyze(db, _load(db, request_id, actor), agent, actor.name)


@app.post("/api/requests/{request_id}/decision", response_model=RequestOut)
def decide(request_id: int, body: DecisionIn, actor: Actor = Depends(require_approver),
           db: Session = Depends(database.get_db), lock: Lock = Depends(get_lock)):
    return services.decide(db, _load(db, request_id, actor), actor.name, body.approve, body.comment, lock)


@app.post("/api/requests/{request_id}/retry-execution", response_model=RequestOut)
def retry_execution(request_id: int, actor: Actor = Depends(require_approver),
                    db: Session = Depends(database.get_db), lock: Lock = Depends(get_lock)):
    return services.execute(db, _load(db, request_id, actor), actor.name, lock)


@app.get("/api/audit", response_model=list[AuditOut])
def audit_log(request_id: int | None = None, actor: Actor = Depends(require_approver),
              db: Session = Depends(database.get_db)):
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(500)
    if request_id is not None:
        q = q.where(AuditLog.request_id == request_id)
    return db.execute(q).scalars().all()


@app.get("/api/audit/verify")
def audit_verify(actor: Actor = Depends(require_approver), db: Session = Depends(database.get_db)):
    return audit.verify_chain(db)


@app.get("/api/stats")
def stats(actor: Actor = Depends(require_approver), db: Session = Depends(database.get_db)):
    return services.stats(db)


@app.get("/metrics")
def prom_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
