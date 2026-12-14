from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import audit, db as database, services
from app.agent import assistant
from app.agent.base import Agent
from app.agent.graph import ClaudePlanner, FallbackPlanner, Planner, RulePlanner
from app.agent.llm_agent import FallbackAgent, LLMAgent
from app.agent.rule_agent import RuleAgent
from app.config import get_settings
from app.locks import Lock, MemoryLock, RedisLock
from app.logging import configure_logging
from app.models import AuditLog, Chunk, Conversation, Document, Request
from app.rag import retrieval
from app.rag.answer import Answerer, ClaudeAnswerer, ExtractiveAnswerer, finalize_citations
from app.rag.embeddings import Embedder, build_embedder
from app.rag.ingest import IngestError, ingest, seed_directory
from app.resilience import SERVICE_ERRORS, CircuitBreaker, call_with_fallback
from app.rbac import PERMISSIONS, ROLE_LEVEL, Actor, get_actor, require
from app.schemas import (AskIn, AskOut, AuditOut, ChatIn, ChatOut, ConversationOut, ConversationSummary,
                         DecisionIn, DocumentDetail, DocumentOut, MeOut, RequestCreate, RequestDetail,
                         RequestOut)

settings = get_settings()
configure_logging(settings.log_level)

_state: dict = {}


def _cached(key, factory):
    if key not in _state:
        _state[key] = factory()
    return _state[key]


def get_llm_breaker() -> CircuitBreaker:
    """One breaker for the Anthropic API, shared by the planner, recommender and answerer."""
    return _cached("llm_breaker", lambda: CircuitBreaker("anthropic", settings.llm_breaker_failures,
                                                         settings.llm_breaker_cooldown_seconds))


# With an API key, each AI component uses Claude and falls back to its rule-based version
# at runtime if the API is down. Without a key, the rule-based version is used directly.
def get_agent() -> Agent:
    return _cached("agent", lambda: FallbackAgent(
        LLMAgent(settings.anthropic_api_key, settings.llm_model, settings.llm_effort), RuleAgent(), get_llm_breaker())
        if settings.anthropic_api_key else RuleAgent())


def get_planner() -> Planner:
    return _cached("planner", lambda: FallbackPlanner(
        ClaudePlanner(settings.anthropic_api_key, settings.llm_model, settings.llm_effort), RulePlanner(),
        get_llm_breaker())
        if settings.anthropic_api_key else RulePlanner())


def get_answerer() -> Answerer:
    return _cached("answerer", lambda: ClaudeAnswerer(settings.anthropic_api_key, settings.llm_model, settings.llm_effort)
                   if settings.anthropic_api_key else ExtractiveAnswerer())


def get_embedder() -> Embedder:
    return _cached("embedder", lambda: build_embedder(settings))


def get_lock() -> Lock:
    return _cached("lock", lambda: RedisLock(settings.redis_url) if settings.redis_url else MemoryLock())


app = FastAPI(title="AI Operations Assistant")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup():
    if database.engine is None:
        database.configure(settings.database_url)
    database.init_schema()
    if settings.seed_sample_docs:
        with database.SessionLocal() as db:
            if not db.execute(select(Document.id).limit(1)).first():
                seed_directory(db, get_embedder(), settings.sample_docs_dir,
                               chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)


@app.exception_handler(services.WorkflowError)
def _workflow_error(_, exc: services.WorkflowError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(SERVICE_ERRORS[0])
@app.exception_handler(SERVICE_ERRORS[1])
def _ai_service_error(_, exc: Exception):
    # Reached only where no local fallback exists, e.g. the embedding service is down
    # (stored vectors come from that model, so a different embedder can't search them).
    return JSONResponse(status_code=503, content={"detail": "an AI service is temporarily unavailable; try again shortly"})


@app.exception_handler(IngestError)
def _ingest_error(_, exc: IngestError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


def _load(db: Session, request_id: int, actor: Actor) -> Request:
    req = db.get(Request, request_id)
    if not req:
        raise HTTPException(404, "request not found")
    if not actor.can("requests:read_all") and req.requester != actor.name:
        raise HTTPException(403, "not your request")
    return req


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/me", response_model=MeOut)
def me(actor: Actor = Depends(get_actor)):
    return MeOut(name=actor.name, role=actor.role, permissions=sorted(actor.permissions))


@app.get("/api/roles")
def roles():
    return {r: sorted(p) for r, p in PERMISSIONS.items()}


# --- service requests (human-in-the-loop workflow) ----------------------------------
@app.post("/api/requests", response_model=RequestOut, status_code=201)
def create_request(body: RequestCreate, actor: Actor = Depends(require("requests:create")),
                   db: Session = Depends(database.get_db), agent: Agent = Depends(get_agent)):
    req = services.submit(db, actor.name, body.title, body.description)
    return services.analyze(db, req, agent)


@app.get("/api/requests", response_model=list[RequestOut])
def list_requests(status: str | None = None, actor: Actor = Depends(get_actor),
                  db: Session = Depends(database.get_db)):
    q = select(Request).order_by(Request.id.desc()).limit(200)
    if not actor.can("requests:read_all"):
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
def decide(request_id: int, body: DecisionIn, actor: Actor = Depends(require("requests:decide")),
           db: Session = Depends(database.get_db), lock: Lock = Depends(get_lock)):
    return services.decide(db, _load(db, request_id, actor), actor.name, body.approve, body.comment, lock)


@app.post("/api/requests/{request_id}/retry-execution", response_model=RequestOut)
def retry_execution(request_id: int, actor: Actor = Depends(require("requests:execute")),
                    db: Session = Depends(database.get_db), lock: Lock = Depends(get_lock)):
    return services.execute(db, _load(db, request_id, actor), actor.name, lock)


# --- RAG: documents and grounded Q&A ------------------------------------------------
def _doc_out(doc: Document, count: int) -> DocumentOut:
    out = DocumentOut.model_validate(doc)
    out.chunk_count = count
    return out


def _visible_levels(actor: Actor) -> list[str]:
    return [r for r, v in ROLE_LEVEL.items() if v <= actor.level]


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents(actor: Actor = Depends(require("docs:read")), db: Session = Depends(database.get_db)):
    counts = select(Chunk.document_id, func.count().label("n")).group_by(Chunk.document_id).subquery()
    rows = db.execute(select(Document, func.coalesce(counts.c.n, 0))
                      .outerjoin(counts, counts.c.document_id == Document.id)
                      .where(Document.access_level.in_(_visible_levels(actor)))
                      .order_by(Document.id.desc())).all()
    return [_doc_out(d, n) for d, n in rows]


@app.get("/api/documents/{document_id}", response_model=DocumentDetail)
def get_document(document_id: int, actor: Actor = Depends(require("docs:read")),
                 db: Session = Depends(database.get_db)):
    doc = db.get(Document, document_id)
    if doc is None or doc.access_level not in _visible_levels(actor):
        raise HTTPException(404, "document not found")
    out = DocumentDetail.model_validate(doc)
    out.chunk_count = len(doc.chunks)
    return out


@app.post("/api/documents", response_model=DocumentOut, status_code=201)
async def upload_document(file: UploadFile = File(...), title: str | None = Form(None),
                          access_level: str = Form("employee"),
                          actor: Actor = Depends(require("docs:write")),
                          db: Session = Depends(database.get_db), embedder: Embedder = Depends(get_embedder)):
    if access_level not in ROLE_LEVEL:
        raise HTTPException(422, f"access_level must be one of {list(ROLE_LEVEL)}")
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
    doc = ingest(db, embedder, filename=file.filename or "upload.txt", data=data, title=title or None,
                 actor=actor.name, access_level=access_level,
                 chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    return _doc_out(doc, len(doc.chunks))


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: int, actor: Actor = Depends(require("docs:delete")),
                    db: Session = Depends(database.get_db)):
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    audit.record(db, actor.name, "document_deleted", None, document_id=doc.id, title=doc.title)
    db.delete(doc)
    db.commit()
    return Response(status_code=204)


@app.post("/api/ask", response_model=AskOut)
def ask(body: AskIn, actor: Actor = Depends(require("docs:read")), db: Session = Depends(database.get_db),
        embedder: Embedder = Depends(get_embedder), answerer: Answerer = Depends(get_answerer),
        breaker: CircuitBreaker = Depends(get_llm_breaker)):
    hits = retrieval.search(db, embedder, body.question, actor.role, settings.retrieval_k, settings.min_score)
    extractive = ExtractiveAnswerer()
    answer, degraded = call_with_fallback(breaker, lambda: answerer.answer(body.question, hits),
                                          lambda: extractive.answer(body.question, hits), component="answerer")
    model = extractive.name if degraded else answerer.name
    answer, citations, invalid = finalize_citations(answer, hits)
    audit.record(db, actor.name, "rag_query", None, question=body.question[:500], model=model, degraded=degraded,
                 retrieved=[h.chunk_id for h in hits], cited=[c["chunk_id"] for c in citations if c["cited"]],
                 invalid_citations=invalid)
    db.commit()
    return AskOut(answer=answer, citations=citations, model=model, degraded=degraded, invalid_citations=invalid)


# --- assistant (LangGraph agent with tool calling) ----------------------------------
@app.post("/api/chat", response_model=ChatOut)
def chat(body: ChatIn, actor: Actor = Depends(require("chat")), db: Session = Depends(database.get_db),
         planner: Planner = Depends(get_planner), embedder: Embedder = Depends(get_embedder),
         agent: Agent = Depends(get_agent)):
    try:
        return assistant.chat(db, actor, body.message, body.conversation_id, planner=planner, embedder=embedder,
                              recommender=agent, k=settings.retrieval_k, min_score=settings.min_score,
                              max_steps=settings.agent_max_steps)
    except assistant.NotFound:
        raise HTTPException(404, "conversation not found")


@app.get("/api/conversations", response_model=list[ConversationSummary])
def list_conversations(actor: Actor = Depends(require("chat")), db: Session = Depends(database.get_db)):
    return db.execute(select(Conversation).where(Conversation.owner == actor.name)
                      .order_by(Conversation.updated_at.desc()).limit(50)).scalars().all()


@app.get("/api/conversations/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: int, actor: Actor = Depends(require("chat")),
                     db: Session = Depends(database.get_db)):
    try:
        return assistant.load_conversation(db, actor, conversation_id)
    except assistant.NotFound:
        raise HTTPException(404, "conversation not found")


# --- audit & ops --------------------------------------------------------------------
@app.get("/api/audit", response_model=list[AuditOut])
def audit_log(request_id: int | None = None, event: str | None = None,
              actor: Actor = Depends(require("audit:read")), db: Session = Depends(database.get_db)):
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(500)
    if request_id is not None:
        q = q.where(AuditLog.request_id == request_id)
    if event:
        q = q.where(AuditLog.event == event)
    return db.execute(q).scalars().all()


@app.get("/api/audit/verify")
def audit_verify(actor: Actor = Depends(require("audit:read")), db: Session = Depends(database.get_db)):
    return audit.verify_chain(db)


@app.get("/api/stats")
def stats(actor: Actor = Depends(require("stats:read")), db: Session = Depends(database.get_db)):
    return services.stats(db)


@app.get("/metrics")
def prom_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
