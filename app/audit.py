import hashlib
import json
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models import AuditLog, utcnow

GENESIS = "0" * 64


def _digest(prev: str, ts, actor, event, request_id, details) -> str:
    payload = json.dumps(
        [ts.isoformat(), actor, event, request_id, details], sort_keys=True, default=str
    )
    return hashlib.sha256((prev + payload).encode()).hexdigest()


def record(db: Session, actor: str, event: str, request_id: int | None = None, **details) -> AuditLog:
    """Add an audit row to the current transaction (caller commits).
    In production, serialize writers (SELECT ... FOR UPDATE / advisory lock) to keep the chain linear."""
    last = db.execute(
        select(AuditLog).order_by(AuditLog.id.desc()).limit(1).with_for_update()
    ).scalar_one_or_none()
    prev = last.hash if last else GENESIS
    ts = utcnow()
    details = json.loads(json.dumps(details, default=str))
    row = AuditLog(
        ts=ts, actor=actor, event=event, request_id=request_id, details=details,
        prev_hash=prev, hash=_digest(prev, ts, actor, event, request_id, details),
    )
    db.add(row)
    db.flush()
    return row


def verify_chain(db: Session) -> dict:
    prev = GENESIS
    rows = db.execute(select(AuditLog).order_by(AuditLog.id)).scalars().all()
    for row in rows:
        expected = _digest(prev, row.ts, row.actor, row.event, row.request_id, row.details)
        if row.prev_hash != prev or row.hash != expected:
            return {"valid": False, "broken_at": row.id, "checked": len(rows)}
        prev = row.hash
    return {"valid": True, "broken_at": None, "checked": len(rows)}
