from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "sqlite:///./dev.db"
    redis_url: str | None = None
    anthropic_api_key: str | None = None
    llm_model: str = "claude-sonnet-5-5"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
