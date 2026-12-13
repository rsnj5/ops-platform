"""Tools the assistant may call. Each one runs with the *caller's* identity and
re-checks RBAC itself: the model never gets more access than the human chatting.

None of these tools executes an operation. `create_service_request` only files a
request; it then waits in the human approval queue like any other request.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import audit, services
from app.agent.base import Agent
from app.models import Request
from app.rag import retrieval
from app.rag.answer import format_sources
from app.rag.embeddings import Embedder
from app.rbac import Actor
from app.resilience import SERVICE_ERRORS


@dataclass
class ToolContext:
    db: Session
    actor: Actor
    embedder: Embedder
    recommender: Agent
    conversation_id: int
    k: int = 5
    min_score: float = 0.05
    sources: list = field(default_factory=list)       # Hits collected this turn, numbered 1..n
    created_this_turn: int = 0


class ToolError(Exception):
    pass


# --- argument schemas ----------------------------------------------------------------
class SearchPolicies(BaseModel):
    query: str = Field(min_length=2, max_length=500, description="What to look up in internal policies and docs")


class CreateServiceRequest(BaseModel):
    title: str = Field(min_length=3, max_length=200, description="Short summary of what the employee needs")
    description: str = Field(min_length=10, max_length=5000, description="Full details, including user names, systems, durations")


class GetRequestStatus(BaseModel):
    request_id: int = Field(ge=1, description="Numeric service request id")


class ListMyRequests(BaseModel):
    pass


# --- implementations -----------------------------------------------------------------
def _search_policies(ctx: ToolContext, a: SearchPolicies) -> dict:
    hits = retrieval.search(ctx.db, ctx.embedder, a.query, ctx.actor.role, ctx.k, ctx.min_score)
    start = len(ctx.sources) + 1
    ctx.sources.extend(hits)
    if not hits:
        return {"text": "No matching documents found.", "found": 0}
    return {"text": "Cite these by number, e.g. [1].\n" + format_sources(hits, start), "found": len(hits),
            "source_numbers": list(range(start, start + len(hits)))}


def _summarize(req: Request) -> dict:
    rec = req.recommendation
    last = req.executions[-1] if req.executions else None
    return {
        "request_id": req.id, "title": req.title, "status": req.status, "requester": req.requester,
        "created_at": req.created_at.isoformat(),
        "proposed_action": rec and {"action": rec.action, "params": rec.params, "risk": rec.risk},
        "last_execution": last and {"status": last.status, "result": last.result, "error": last.error},
    }


def _create_service_request(ctx: ToolContext, a: CreateServiceRequest) -> dict:
    if not ctx.actor.can("requests:create"):
        raise ToolError("you are not allowed to create service requests")
    if ctx.created_this_turn >= 1:
        raise ToolError("only one service request can be created per message; ask the user to confirm another")
    ctx.created_this_turn += 1
    req = services.submit(ctx.db, ctx.actor.name, a.title, a.description, via="assistant",
                          conversation_id=ctx.conversation_id)
    req = services.analyze(ctx.db, req, ctx.recommender)
    out = _summarize(req)
    out["next_step"] = ("Waiting for human approval by an approver. Nothing has been executed."
                        if req.status == "ANALYZED" else
                        "Automatic analysis failed; an operator will review it.")
    return out


def _get_request_status(ctx: ToolContext, a: GetRequestStatus) -> dict:
    req = ctx.db.get(Request, a.request_id)
    if req is None:
        raise ToolError(f"request {a.request_id} not found")
    if not ctx.actor.can("requests:read_all") and req.requester != ctx.actor.name:
        raise ToolError(f"you can only view your own requests; request {a.request_id} belongs to someone else")
    return _summarize(req)


def _list_my_requests(ctx: ToolContext, a: ListMyRequests) -> dict:
    rows = ctx.db.execute(select(Request).where(Request.requester == ctx.actor.name)
                          .order_by(Request.id.desc()).limit(10)).scalars().all()
    return {"requests": [{"request_id": r.id, "title": r.title, "status": r.status} for r in rows]}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[ToolContext, Any], dict]
    writes: bool = False

    def schema(self) -> dict:
        s = self.args.model_json_schema()
        # Strict tool schemas accept a subset of JSON Schema; keep type/description/enum and
        # let pydantic enforce lengths and ranges when the call is executed.
        props = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "description", "enum")}
                 for k, v in s.get("properties", {}).items()}
        return {"name": self.name, "description": self.description, "strict": True,
                "input_schema": {"type": "object", "properties": props,
                                 "required": list(props), "additionalProperties": False}}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_policies",
         "Semantic search over indexed internal documents (policies, runbooks, FAQs). Use for any "
         "question about rules, entitlements, procedures or how-tos. Returns numbered sources to cite.",
         SearchPolicies, _search_policies),
    Tool("create_service_request",
         "File a service request on the user's behalf (access, password reset, quota, or anything "
         "needing IT/ops). It is NOT executed: it goes to a human approver. Only call this when the "
         "user clearly asks for something to be done, not for questions.",
         CreateServiceRequest, _create_service_request, writes=True),
    Tool("get_request_status",
         "Look up the status, proposed action and execution result of a service request by id.",
         GetRequestStatus, _get_request_status),
    Tool("list_my_requests", "List the current user's 10 most recent service requests.",
         ListMyRequests, _list_my_requests),
]}


def run_tool(ctx: ToolContext, name: str, raw_args: dict) -> tuple[dict, bool]:
    """Validate, execute and audit one tool call. Returns (result, is_error)."""
    tool = TOOLS.get(name)
    request_id = None
    try:
        if tool is None:
            raise ToolError(f"unknown tool {name!r}")
        args = tool.args.model_validate(raw_args or {})
        result, is_error = tool.fn(ctx, args), False
        request_id = result.get("request_id")
    except ValidationError as exc:
        result, is_error = {"error": "invalid arguments: " + "; ".join(e["msg"] for e in exc.errors())}, True
    except ToolError as exc:
        result, is_error = {"error": str(exc)}, True
    except services.WorkflowError as exc:
        result, is_error = {"error": exc.message}, True
    except SERVICE_ERRORS as exc:   # e.g. the embedding service is down: report it, keep the turn alive
        result, is_error = {"error": f"{name} is temporarily unavailable ({type(exc).__name__}); try again shortly"}, True
    audit.record(ctx.db, ctx.actor.name, "assistant_tool_call", request_id,
                 conversation_id=ctx.conversation_id, tool=name,
                 args=raw_args,
                 ok=not is_error, error=result.get("error"))
    ctx.db.commit()
    return result, is_error
