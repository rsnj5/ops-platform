from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


engine = None
SessionLocal = None


def configure(url: str, **kwargs) -> None:
    global engine, SessionLocal
    engine = create_engine(url, pool_pre_ping=True, **kwargs)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_schema() -> None:
    from sqlalchemy import text
    from app import models  # noqa: F401  (register tables)
    is_pg = engine.dialect.name == "postgresql"
    if is_pg:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)  # swap for Alembic migrations in production
    if is_pg:
        with engine.begin() as conn:  # approximate-nearest-neighbour index for cosine search
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                "ON chunks USING hnsw (embedding vector_cosine_ops)"
            ))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
