import time
from contextlib import contextmanager
from typing import Protocol


class Lock(Protocol):
    def acquire(self, key: str, ttl: int = 60) -> bool: ...
    def release(self, key: str) -> None: ...


class MemoryLock:
    def __init__(self):
        self._held: dict[str, float] = {}

    def acquire(self, key: str, ttl: int = 60) -> bool:
        now = time.time()
        if self._held.get(key, 0) > now:
            return False
        self._held[key] = now + ttl
        return True

    def release(self, key: str) -> None:
        self._held.pop(key, None)


class RedisLock:
    def __init__(self, url: str):
        import redis
        self._r = redis.Redis.from_url(url)

    def acquire(self, key: str, ttl: int = 60) -> bool:
        return bool(self._r.set(f"lock:{key}", "1", nx=True, ex=ttl))

    def release(self, key: str) -> None:
        self._r.delete(f"lock:{key}")


@contextmanager
def held(lock: Lock, key: str, ttl: int = 60):
    ok = lock.acquire(key, ttl)
    try:
        yield ok
    finally:
        if ok:
            lock.release(key)
