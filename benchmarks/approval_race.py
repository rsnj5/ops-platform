"""Load test: many approvers approve the same request at the same moment.

    .venv/bin/python benchmarks/approval_race.py
    .venv/bin/python benchmarks/approval_race.py --compare-ref 927b825   # also run the code before the fix

Needs Docker. Every approver loads the request before any of them decides, then all of
them approve at once. Each request must execute exactly once.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def worker(pg: str, redis_url: str, requests: int, approvers: int) -> None:
    """Runs in a subprocess whose PYTHONPATH selects which version of `app` is tested."""
    import logging
    import structlog
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    from sqlalchemy import func, select
    from app import db as database, services
    from app.agent.rule_agent import RuleAgent
    from app.locks import RedisLock
    from app.models import Execution, Request

    database.configure(pg, pool_size=approvers, max_overflow=5)
    database.init_schema()
    lock = RedisLock(redis_url)

    def approve(rid: int, i: int, barrier: threading.Barrier) -> str:
        with database.SessionLocal() as db:
            req = db.get(Request, rid)
            barrier.wait()
            try:
                services.decide(db, req, f"approver{i}", True, "", lock)
                return "approved"
            except services.WorkflowError as exc:
                return f"rejected with {exc.status_code}"
            except Exception as exc:
                return type(exc).__name__

    outcomes: Counter = Counter()
    with ThreadPoolExecutor(approvers) as pool:
        for _ in range(requests):
            with database.SessionLocal() as db:
                req = services.submit(db, "alice", "Reset my password", "Please reset the password for user: alice")
                rid = services.analyze(db, req, RuleAgent()).id
            barrier = threading.Barrier(approvers)
            outcomes.update(pool.map(lambda i: approve(rid, i, barrier), range(approvers)))
    with database.SessionLocal() as db:
        per_request = db.scalars(select(func.count()).select_from(Execution).group_by(Execution.request_id)).all()
    print(f"  attempts              {requests * approvers}  {dict(outcomes)}")
    print(f"  total executions      {sum(per_request)}  (should be {requests})")
    print(f"  executed repeatedly   {sum(n > 1 for n in per_request)} of {requests} requests")


def run(label: str, code: Path, args) -> None:
    from _containers import postgres, redis
    print(label, flush=True)
    with postgres() as pg, redis() as redis_url:
        subprocess.run([sys.executable, __file__, "--worker", pg, redis_url,
                        "--requests", str(args.requests), "--approvers", str(args.approvers)],
                       check=True, env={**os.environ, "PYTHONPATH": str(code)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--approvers", type=int, default=20)
    ap.add_argument("--compare-ref", help="git ref whose app/ is also tested")
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(*a.worker, a.requests, a.approvers)
        sys.exit()
    if a.compare_ref:
        with tempfile.TemporaryDirectory() as tmp:
            tar = subprocess.run(["git", "archive", a.compare_ref, "app"], cwd=ROOT, check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", tmp], input=tar.stdout, check=True)
            run(f"Code at {a.compare_ref}", Path(tmp), a)
    run("Current code", ROOT, a)
