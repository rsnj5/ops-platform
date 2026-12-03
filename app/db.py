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
    from app import models  # noqa: F401  (register tables)
    Base.metadata.create_all(engine)  # swap for Alembic migrations in production


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
