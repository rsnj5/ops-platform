"""Runs one assistant turn and persists the conversation."""
from sqlalchemy.orm import Session

from app import audit
from app.agent.base import Agent
from app.agent.graph import GRAPH, Planner
from app.agent.tools import ToolContext
from app.logging import log
from app.models import Conversation, utcnow
from app.rag.answer import finalize_citations
from app.rag.embeddings import Embedder
from app.rbac import Actor


class NotFound(Exception):
    pass


LIMITED_MODE_NOTE = ("(The AI service is unavailable right now, so I answered in limited mode. "
                     "Simple questions and requests still work; try again later for a fuller answer.)")


def load_conversation(db: Session, actor: Actor, conversation_id: int) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.owner != actor.name:   # conversations are private to their owner
        raise NotFound()
    return conv


def chat(db: Session, actor: Actor, message: str, conversation_id: int | None, *,
         planner: Planner, embedder: Embedder, recommender: Agent, k: int, min_score: float,
         max_steps: int) -> dict:
    if conversation_id is None:
        conv = Conversation(owner=actor.name, title=message[:80], messages=[], transcript=[])
        db.add(conv)
        db.flush()
    else:
        conv = load_conversation(db, actor, conversation_id)

    ctx = ToolContext(db=db, actor=actor, embedder=embedder, recommender=recommender,
                      conversation_id=conv.id, k=k, min_score=min_score)
    history = list(conv.messages) + [{"role": "user", "content": message}]
    out = GRAPH.invoke(
        {"messages": history, "pending": [], "steps": 0, "final": None, "actions": [], "degraded": False},
        config={"configurable": {"planner": planner, "ctx": ctx, "max_steps": max_steps},
                "recursion_limit": 4 * max_steps + 4},
    )
    reply = out["final"] or ""
    reply, sources, invalid = finalize_citations(reply, ctx.sources)
    if out["degraded"]:   # shown to the user only; the model-facing history keeps the plain reply
        reply = f"{reply}\n\n{LIMITED_MODE_NOTE}"

    conv.messages = out["messages"]
    conv.transcript = list(conv.transcript) + [
        {"role": "user", "text": message},
        {"role": "assistant", "text": reply, "sources": sources, "actions": out["actions"]},
    ]
    conv.updated_at = utcnow()
    audit.record(db, actor.name, "assistant_turn", None, conversation_id=conv.id, planner=planner.name,
                 tools=[a["tool"] for a in out["actions"]],
                 cited_documents=sorted({s["document_id"] for s in sources if s["cited"]}),
                 degraded=out["degraded"], invalid_citations=invalid)
    db.commit()
    log.info("assistant_turn", conversation_id=conv.id, tools=len(out["actions"]), degraded=out["degraded"])
    return {"conversation_id": conv.id, "reply": reply, "sources": sources, "actions": out["actions"],
            "degraded": out["degraded"], "invalid_citations": invalid}
