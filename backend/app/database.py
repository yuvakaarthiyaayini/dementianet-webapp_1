"""
SQLAlchemy engine/session setup. Uses SQLite by default; switching to
PostgreSQL later only requires changing DATABASE_URL — no code changes
in the models or routes are needed.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}

engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    # Import models so they're registered on Base before create_all.
    from app.models import assessment  # noqa: F401
    Base.metadata.create_all(bind=engine)
