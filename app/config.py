from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "sqlite:///./dev.db"
    redis_url: str | None = None
    anthropic_api_key: str | None = None
    llm_model: str = "claude-sonnet-5-5"
    llm_effort: str = "low"          # low | medium | high
    log_level: str = "INFO"
    llm_timeout_seconds: float = 60.0  # per API call; the SDK default is 10 minutes
    llm_max_retries: int = 2           # SDK retries with backoff before we fall back
    # After this many consecutive API failures, skip the API for the cooldown and use rules.
    llm_breaker_failures: int = 3
    llm_breaker_cooldown_seconds: float = 30.0

    # --- RAG -------------------------------------------------------------------
    embedding_provider: str = "hash"   # hash (local, deterministic) | voyage
    voyage_api_key: str | None = None
    voyage_model: str = "voyage-3.5"
    embedding_dim: int = 1024          # must match the pgvector column; re-index if changed
    chunk_size: int = 800              # characters
    chunk_overlap: int = 150
    retrieval_k: int = 5
    hnsw_ef_search: int = 400          # candidates pgvector's HNSW scan keeps (1-1000); higher = better recall, slower
    min_score: float = 0.05            # cosine similarity floor for a chunk to count as a source
    max_upload_mb: int = 10
    seed_sample_docs: bool = False     # ingest docs/sample/* on startup when the index is empty
    sample_docs_dir: str = "docs/sample"

    # --- Agent -----------------------------------------------------------------
    agent_max_steps: int = 6

    cors_origins: str = "http://localhost:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
