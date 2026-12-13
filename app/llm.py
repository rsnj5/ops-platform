"""Shared Anthropic client helpers."""
from functools import lru_cache

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache
def client(api_key: str):
    from anthropic import Anthropic
    from app.config import get_settings
    s = get_settings()
    return Anthropic(api_key=api_key, timeout=s.llm_timeout_seconds, max_retries=s.llm_max_retries)


def create(api_key: str, **kwargs):
    """messages.create with server-side refusal fallbacks enabled.

    `fallbacks="default"` lets the API re-run a request the primary model declines on
    an appropriate fallback model inside the same call. Callers must still check
    `stop_reason == "refusal"` (the whole chain can decline)."""
    return client(api_key).beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)


def text_of(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text").strip()
