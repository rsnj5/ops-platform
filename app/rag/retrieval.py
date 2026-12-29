"""Vector similarity search over chunks (pgvector cosine distance on PostgreSQL)."""
import math
from dataclasses import dataclass

from sqlalchemy import Float, cast, func, literal, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Chunk, Document
from app.rag.embeddings import Embedder
from app.rbac import ROLE_LEVEL


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    title: str
    section: str | None
    page: int | None
    text: str
    score: float

    def citation(self, n: int) -> dict:
        snippet = self.text if len(self.text) <= 300 else self.text[:297].rsplit(" ", 1)[0] + "..."
        return {"n": n, "document_id": self.document_id, "chunk_id": self.chunk_id, "title": self.title,
                "section": self.section, "page": self.page, "snippet": snippet, "score": round(self.score, 4)}


def _allowed_levels(role: str) -> list[str]:
    lvl = ROLE_LEVEL[role]
    return [r for r, v in ROLE_LEVEL.items() if v <= lvl]


def search(db: Session, embedder: Embedder, query: str, role: str, k: int = 5,
           min_score: float = 0.0) -> list[Hit]:
    """Top-k chunks the role may see, from documents embedded with this embedder."""
    q = embedder.embed_query(query)
    base = (select(Chunk, Document.title)
            .join(Document, Chunk.document_id == Document.id)
            .where(Document.embedding_model == embedder.name)
            .where(Document.access_level.in_(_allowed_levels(role))))

    if db.get_bind().dialect.name == "postgresql":
        from pgvector.sqlalchemy import Vector
        # Transaction-local. pgvector's default (40) loses too many true neighbours, and the
        # access-level filter runs after the index scan, so it needs spare candidates.
        db.execute(select(func.set_config("hnsw.ef_search", str(get_settings().hnsw_ef_search), True)))
        dist = Chunk.embedding.op("<=>", return_type=Float)(cast(literal(q, Vector(embedder.dim)), Vector(embedder.dim)))
        rows = db.execute(base.add_columns(dist.label("dist")).order_by(dist).limit(k)).all()
        hits = [Hit(c.id, c.document_id, t, c.section, c.page, c.text, 1.0 - float(d)) for c, t, d in rows]
    else:  # portable fallback (SQLite in tests): brute-force cosine in Python
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        scored = []
        for c, t in db.execute(base).all():
            e = c.embedding
            en = math.sqrt(sum(x * x for x in e)) or 1.0
            scored.append(Hit(c.id, c.document_id, t, c.section, c.page, c.text,
                              sum(a * b for a, b in zip(q, e)) / (qn * en)))
        hits = sorted(scored, key=lambda h: h.score, reverse=True)[:k]
    return [h for h in hits if h.score >= min_score]
