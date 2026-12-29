"""Speed and recall of the app's vector search at scale, against exact search.

    .venv/bin/python benchmarks/hnsw_search.py

Needs Docker. Uses synthetic text, so it measures the index, not answer quality (see
retrieval_accuracy.py for that). Recall@5 = share of the exact top 5 that HNSW also returns.
"""
import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import insert, text

from _containers import postgres
from app import db as database
from app.config import get_settings
from app.models import Chunk, Document
from app.rag.embeddings import HashEmbedder
from app.rag.retrieval import search

VOCAB = [a + b for a in "ba ce di fo gu ka le mi no pu ra se ti vo zu".split()
         for b in "lark ment ton rix dale quor vane psi holt bern mund wick".split()]
LEVELS = ["employee", "employee", "approver", "admin"]
PER_DOC = 100


def load(db, emb, n_chunks: int, rng: random.Random) -> list[list[str]]:
    topics = []
    for d in range(n_chunks // PER_DOC):
        doc = Document(title=f"doc {d}", filename="synthetic", content_hash=str(d), access_level=LEVELS[d % 4],
                       embedding_model=emb.name, uploaded_by="bench")
        db.add(doc)
        db.flush()
        topic = rng.sample(VOCAB, 25)
        texts = [" ".join(rng.choices(topic, k=60) + rng.choices(VOCAB, k=40)) for _ in range(PER_DOC)]
        db.execute(insert(Chunk), [{"document_id": doc.id, "ordinal": i, "page": 1, "text": t, "embedding": v}
                                   for i, (t, v) in enumerate(zip(texts, emb.embed_documents(texts)))])
        topics.append(topic)
    db.commit()
    return topics


def measure(db, emb, queries: list[str]) -> tuple[list[set[int]], float, float]:
    found, ms = [], []
    for q in queries[:20]:      # warm the cache
        search(db, emb, q, "employee", 5)
    for q in queries:
        start = time.perf_counter()
        hits = search(db, emb, q, "employee", 5)
        ms.append((time.perf_counter() - start) * 1000)
        found.append({h.chunk_id for h in hits})
    return found, statistics.median(ms), sorted(ms)[int(0.95 * len(ms))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=int, default=20_000)
    ap.add_argument("--queries", type=int, default=200)
    a = ap.parse_args()
    settings, rng = get_settings(), random.Random(1)
    emb = HashEmbedder(settings.embedding_dim)
    with postgres() as url:
        database.configure(url)
        database.init_schema()
        with database.engine.begin() as conn:   # load first, index after: much faster
            conn.execute(text("DROP INDEX chunks_embedding_hnsw"))
        with database.SessionLocal() as db:
            topics = load(db, emb, a.chunks, rng)
            queries = [" ".join(rng.sample(rng.choice(topics), 6)) for _ in range(a.queries)]
            db.execute(text("ANALYZE"))
            db.commit()
            exact, p50, p95 = measure(db, emb, queries)
            db.commit()
            print(f"{a.chunks} chunks, {a.queries} queries as an employee")
            print(f"  exact (no index)       p50 {p50:5.1f} ms   p95 {p95:5.1f} ms", flush=True)
            db.execute(text("SET maintenance_work_mem = '512MB'"))
            db.commit()
        database.init_schema()                  # the app's own index definition
        with database.SessionLocal() as db:
            for ef in sorted({40, settings.hnsw_ef_search}):
                settings.hnsw_ef_search = ef
                got, p50, p95 = measure(db, emb, queries)
                db.commit()
                recall = sum(len(g & e) for g, e in zip(got, exact)) / sum(map(len, exact))
                print(f"  HNSW ef_search={ef:<4}    p50 {p50:5.1f} ms   p95 {p95:5.1f} ms   recall@5 {recall:.1%}",
                      flush=True)
        time.sleep(1)                           # let PostgreSQL flush its statistics
        with database.engine.connect() as conn:
            scans = conn.scalar(text("SELECT idx_scan FROM pg_stat_user_indexes "
                                     "WHERE indexrelname = 'chunks_embedding_hnsw'"))
        print(f"  index scans: {scans}")
        database.engine.dispose()


if __name__ == "__main__":
    main()
