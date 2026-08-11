"""Polaczenie i tworzenie schematu.

Swiadomie synchroniczne SQLAlchemy: to wsadowy ETL na ~230 wierszach plus jeden
endpoint odczytu. Async nie dalby tu nic poza ryzykiem (MissingGreenlet, lazy load).
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from harvester.config import settings
from harvester.models import Base

engine = create_engine(settings.database_url, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_schema(drop: bool = False) -> None:
    """Tworzy rozszerzenie pgvector i tabele.

    Brak Alembica jest tu celowy: schemat powstaje raz, a `ingest` i tak jest
    idempotentny przez pelne przeladowanie. W projekcie produkcyjnym byloby to
    Alembic od pierwszego dnia.
    """
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
