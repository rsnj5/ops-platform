"""Does search find the right policy section? Labelled questions over docs/sample.

    .venv/bin/python benchmarks/retrieval_accuracy.py
    EMBEDDING_PROVIDER=voyage VOYAGE_API_KEY=... .venv/bin/python benchmarks/retrieval_accuracy.py

No Docker needed: runs on in-memory SQLite, where search is exact. DIRECT questions reuse the
documents' wording; PARAPHRASED ones mostly avoid it, so they show whether the embedder
captures meaning. Don't tune the questions to raise the score.
"""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import structlog
from sqlalchemy import func, select
from sqlalchemy.pool import StaticPool

from app import db as database
from app.config import get_settings
from app.models import Chunk, Document
from app.rag.embeddings import build_embedder
from app.rag.ingest import seed_directory
from app.rag.retrieval import search

# (question, section that answers it)
DIRECT = [
    ("What must an access request name?", "Requesting access"),
    ("Who approves access grants?", "Approval"),
    ("How long is standard access granted for?", "Duration limits"),
    ("How long can contractors have access?", "Duration limits"),
    ("When is access revoked?", "Revocation"),
    ("How many vCPUs does each team start with?", "Default quotas"),
    ("What is the default GPU quota?", "Default quotas"),
    ("What is the maximum units in a single quota request?", "Requesting more quota"),
    ("When is unused quota reclaimed?", "Review"),
    ("What is a SEV1 incident?", "Severity levels"),
    ("Who can declare an incident?", "Declaring an incident"),
    ("How often are status updates posted for SEV2?", "Communication"),
    ("When is a postmortem required?", "After the incident"),
    ("How long must passwords be?", "Password requirements"),
    ("After how many failed sign-in attempts is an account locked?", "Account lockout"),
    ("Is MFA mandatory for employees?", "Multi-factor authentication"),
    ("Can I share credentials with IT staff?", "Sharing credentials"),
    ("How many days of annual leave do employees receive?", "Annual leave"),
    ("When is a doctor's note required for sick leave?", "Sick leave"),
    ("What is the hotel spend cap per night?", "Business travel"),
    ("When must expense claims be submitted?", "Expenses"),
]
PARAPHRASED = [
    ("What details do I give to get into the data warehouse?", "Requesting access"),
    ("Can I sign off on my own permissions?", "Approval"),
    ("When does my prod server login run out?", "Duration limits"),
    ("Someone left the company, what happens to their logins?", "Revocation"),
    ("How much storage do we get out of the box?", "Default quotas"),
    ("My team needs extra compute, what do I submit?", "Requesting more quota"),
    ("How quickly will someone look at my request for more capacity?", "Review"),
    ("Customers can't use the site, how serious is that?", "Severity levels"),
    ("The website is down, who do I contact?", "Declaring an incident"),
    ("How frequently should we tell people what's going on in an outage?", "Communication"),
    ("Do we write a report once the outage is fixed?", "After the incident"),
    ("Can I use my old password again?", "Password requirements"),
    ("I typed my password wrong too many times, now what?", "Account lockout"),
    ("Is a text message code okay for logging in?", "Multi-factor authentication"),
    ("A support technician asked for my login details, should I tell them?", "Sharing credentials"),
    ("How much holiday do I get?", "Annual leave"),
    ("Can vacation be rolled into January?", "Annual leave"),
    ("I have the flu, do I need medical proof?", "Sick leave"),
    ("How early should I reserve my flight?", "Business travel"),
    ("How do I get reimbursed for a taxi?", "Expenses"),
]


def main() -> None:
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    s = get_settings()
    emb = build_embedder(s)
    database.configure("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    database.init_schema()
    with database.SessionLocal() as db:
        seed_directory(db, emb, str(ROOT / "docs/sample"), chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
        unknown = {sec for _, sec in DIRECT + PARAPHRASED} - set(db.scalars(select(Chunk.section)))
        if unknown:
            sys.exit(f"questions point at sections that don't exist: {sorted(unknown)}")
        print(f"{emb.name}: {db.scalar(select(func.count(Document.id)))} documents, "
              f"{db.scalar(select(func.count(Chunk.id)))} chunks")
        ranks: dict[str, int] = {}      # question -> position of the right section, 0 = not in the top 5
        for q, section in DIRECT + PARAPHRASED:
            found = [h.section for h in search(db, emb, q, "employee", 5, s.min_score)]
            ranks[q] = found.index(section) + 1 if section in found else 0
    for label, questions in (("direct", DIRECT), ("paraphrased", PARAPHRASED), ("all", DIRECT + PARAPHRASED)):
        r = [ranks[q] for q, _ in questions]
        recall = "   ".join(f"recall@{k} {sum(0 < x <= k for x in r) / len(r):4.0%}" for k in (1, 3, 5))
        print(f"  {label:<12} {len(r):>2} questions   {recall}   MRR {sum(1 / x for x in r if x) / len(r):.2f}")
    print("Missed:", *(f"  {q}" for q, x in ranks.items() if not x), sep="\n")


if __name__ == "__main__":
    main()
