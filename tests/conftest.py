"""Shared fixtures. Every test runs on SQLite; set TEST_DATABASE_URL to also run the database tests on Postgres:

    TEST_DATABASE_URL=postgresql+asyncpg://app:app@localhost:5432/app_test uv run pytest
"""

from __future__ import annotations

import json
import os
from datetime import date

import pytest

from app.config import PROJECT_ROOT
from app.db import Base, create_schema, make_engine, make_sessionmaker
from app.llm import LLMResponse, ToolCall, Usage
from app.rag import HashingEmbedder
from app.seed import seed
from app.tools import ToolContext

PG_URL = os.environ.get("TEST_DATABASE_URL")
DATA_DIR = PROJECT_ROOT / "data"
FAQ_FILE = str(DATA_DIR / "faq.json")
DATABASES = ["sqlite"] + (["postgres"] if PG_URL else [])


def applicant(case_ref: str) -> dict:
    """The synthetic applicant who owns `case_ref`, straight from data/applicants.json."""
    rows = json.loads((DATA_DIR / "applicants.json").read_text(encoding="utf-8"))
    return next(a for a in rows if a["case"]["ref"] == case_ref)


def dob(case_ref: str) -> date:
    return date.fromisoformat(applicant(case_ref)["date_of_birth"])


async def _fresh_database(url: str):
    engine = make_engine(url)
    if url.startswith("postgresql"):
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
    await create_schema(engine)
    return engine


@pytest.fixture(params=DATABASES)
def database_url(request, tmp_path) -> str:
    return f"sqlite+aiosqlite:///{tmp_path}/test.db" if request.param == "sqlite" else PG_URL


@pytest.fixture
async def sessions(database_url):
    """A seeded database: 50 applicants, 25 FAQ entries (50 chunks)."""
    engine = await _fresh_database(database_url)
    sm = make_sessionmaker(engine)
    await seed(sm, HashingEmbedder(), DATA_DIR, FAQ_FILE)
    yield sm
    await engine.dispose()


@pytest.fixture
def ctx(sessions) -> ToolContext:
    """A chat session verified for case EV-0003 (waiting_for_documents)."""
    return ToolContext(sessions=sessions, embedder=HashingEmbedder(), case_ref="EV-0003")


def call(name: str, i: int = 0, /, **args) -> ToolCall:
    return ToolCall(id=f"call-{i}-{name}", name=name, args=args)


def respond(*calls: ToolCall, text: str = "") -> LLMResponse:
    return LLMResponse(text=text, tool_calls=list(calls), usage=Usage(100, 20))
