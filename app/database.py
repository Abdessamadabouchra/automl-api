"""Connexion à la base : SQLite en local, PostgreSQL (Neon) dans le cloud."""
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

url = os.getenv("DATABASE_URL", "sqlite:///./automl.db")
# Neon fournit une URL "postgresql://" : on précise le pilote psycopg 3.
for prefix in ("postgresql://", "postgres://"):
    if url.startswith(prefix):
        url = "postgresql+psycopg://" + url[len(prefix):]

connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
# pool_pre_ping : rouvre la connexion si la base gratuite s'est mise en veille.
engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    with SessionLocal() as db:
        yield db
