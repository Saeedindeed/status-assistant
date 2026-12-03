"""Database models (SQLAlchemy 2, async). Postgres + pgvector in production, SQLite in tests.

Personal data (date of birth, passport number, email) lives only in `applicants`. The tools read cases and
documents and never select those columns, so personal data cannot reach the model by accident.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

EMBED_DIM = 256  # every embedder in rag.py returns vectors of this size


def utcnow() -> datetime:
    return datetime.now(UTC)


class Embedding(TypeDecorator):
    """A vector column: pgvector `vector(n)` on Postgres, a JSON list on SQLite."""

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())

    def process_result_value(self, value, dialect):
        return None if value is None else [float(v) for v in value]


class Base(DeclarativeBase):
    pass


class Applicant(Base):
    __tablename__ = "applicants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    date_of_birth: Mapped[date] = mapped_column(Date)  # personal: used only by security.verify_identity
    passport_number: Mapped[str] = mapped_column(String(20))  # personal: never read by any tool
    email: Mapped[str] = mapped_column(String(120))  # personal
    preferred_language: Mapped[str] = mapped_column(String(2))  # "ar" or "en"

    cases: Mapped[list[Case]] = relationship(back_populates="applicant")


class Case(Base):
    __tablename__ = "cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ref: Mapped[str] = mapped_column(String(16), unique=True, index=True)  # e.g. EV-0012
    applicant_id: Mapped[int] = mapped_column(ForeignKey("applicants.id"))
    institution: Mapped[str] = mapped_column(String(160))
    degree: Mapped[str] = mapped_column(String(160))
    status: Mapped[str] = mapped_column(String(32))  # one of tools.CASE_STATUSES
    opened_on: Mapped[date] = mapped_column(Date)
    expected_by: Mapped[date | None] = mapped_column(Date, nullable=True)
    fee_due_usd: Mapped[float] = mapped_column(Float, default=0.0)

    applicant: Mapped[Applicant] = relationship(back_populates="cases")
    documents: Mapped[list[CaseDocument]] = relationship(back_populates="case")


class CaseDocument(Base):
    __tablename__ = "case_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    kind: Mapped[str] = mapped_column(String(40))  # degree_certificate, transcript, passport_copy, consent_form
    state: Mapped[str] = mapped_column(String(16))  # received | missing | rejected
    # Free text written by staff or copied from an upload. Untrusted: it is wrapped before the model sees it.
    note: Mapped[str] = mapped_column(Text, default="")

    case: Mapped[Case] = relationship(back_populates="documents")


class FaqChunk(Base):
    """One FAQ entry in one language. The same faq_id appears once in English and once in Arabic."""

    __tablename__ = "faq_chunks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # e.g. faq-07-ar
    faq_id: Mapped[str] = mapped_column(String(16), index=True)  # e.g. faq-07
    topic: Mapped[str] = mapped_column(String(32))
    language: Mapped[str] = mapped_column(String(2))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Embedding(EMBED_DIM))


class Handoff(Base):
    """A conversation the assistant passed to a person. Staff read these from GET /v1/handoffs."""

    __tablename__ = "handoffs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_ref: Mapped[str] = mapped_column(String(16), index=True)
    reason: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(2))
    status: Mapped[str] = mapped_column(String(16), default="open")  # open | closed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConversationLog(Base):
    """One row per /v1/chat call: what ran, how long it took, what it cost. No personal data."""

    __tablename__ = "conversation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True)
    case_ref: Mapped[str] = mapped_column(String(16), index=True)
    tools: Mapped[list] = mapped_column(JSON)  # e.g. [{"name": "get_case_status", "ok": true}]
    steps: Mapped[int] = mapped_column(Integer)
    stop_reason: Mapped[str] = mapped_column(String(32))
    needs_human: Mapped[bool] = mapped_column(Boolean)
    language: Mapped[str] = mapped_column(String(2))
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def make_engine(url: str) -> AsyncEngine:
    return create_async_engine(url, pool_pre_ping=True)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_schema(engine: AsyncEngine) -> None:
    """Create the pgvector extension (Postgres only) and every table. Used by tests and the local demo.

    Production uses Alembic migrations instead (alembic/versions/), which build the same schema.
    """
    async with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            await conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.run_sync(Base.metadata.create_all)
