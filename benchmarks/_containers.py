"""Throwaway Docker containers, so a benchmark can never touch the project's database."""
import subprocess
import time
from contextlib import contextmanager


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


@contextmanager
def _container(image: str, port: int, *options: str, command: tuple[str, ...] = ()):
    cid = _docker("run", "-d", "--rm", *options, "-p", f"127.0.0.1::{port}", image, *command)
    try:
        yield cid, _docker("port", cid, f"{port}/tcp").splitlines()[0]
    finally:
        _docker("stop", "-t", "2", cid)


@contextmanager
def postgres():
    # deadlock_timeout: the code before the race fix deadlocks often; detect it in 0.1 s, not 1 s
    with _container("pgvector/pgvector:pg16", 5432, "--shm-size=1g", "-e", "POSTGRES_PASSWORD=bench",
                    command=("postgres", "-c", "deadlock_timeout=100ms")) as (cid, addr):
        for _ in range(60):
            # -h: the image's temporary init server only listens on the socket
            if subprocess.run(["docker", "exec", cid, "pg_isready", "-h", "127.0.0.1", "-U", "postgres"],
                              capture_output=True).returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("PostgreSQL did not start")
        yield f"postgresql+psycopg://postgres:bench@{addr}/postgres"


@contextmanager
def redis():
    with _container("redis:7", 6379) as (_, addr):
        yield f"redis://{addr}/0"
