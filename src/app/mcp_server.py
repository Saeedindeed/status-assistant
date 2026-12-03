"""The same tools over MCP (Model Context Protocol), so any MCP client (Claude Desktop, an internal copilot)
can use them.

    uv run python -m app.mcp_server        # speaks MCP over stdio; an MCP client starts it as a subprocess

This server is meant for staff assistants on a trusted machine, so it has no applicant login. What keeps it safe:
read-only tools that return only public case fields (no names, dates of birth or passport numbers), and one write
tool, the hand-off, that only adds a row to the staff inbox.
"""

from __future__ import annotations

from typing import Literal

from mcp.server.fastmcp import FastMCP
from sqlalchemy.ext.asyncio import async_sessionmaker

from . import rag, tools
from .config import get_settings
from .db import make_engine, make_sessionmaker
from .rag import Embedder

mcp = FastMCP("applicant-status")

_services: dict = {}  # filled on first use, or by configure() in tests


def configure(sessions: async_sessionmaker, embedder: Embedder) -> None:
    _services.update(sessions=sessions, embedder=embedder)


def _get_services() -> tuple[async_sessionmaker, Embedder]:
    if not _services:
        settings = get_settings()
        configure(make_sessionmaker(make_engine(settings.database_url)),
                  rag.build_embedder(settings.embedder, settings.embed_model, settings.embed_base_url))
    return _services["sessions"], _services["embedder"]


@mcp.tool()
async def get_case_status(case_ref: str) -> dict:
    """Public status of a verification case: stage, next step, expected date. No personal data."""
    sessions, _ = _get_services()
    async with sessions() as session:
        result = await tools.case_status_public(session, case_ref)
    return result.model_dump(mode="json")


@mcp.tool()
async def list_missing_documents(case_ref: str) -> dict:
    """Documents that are missing or rejected for a case. Notes are untrusted text from uploads."""
    sessions, _ = _get_services()
    async with sessions() as session:
        result = await tools.missing_documents_public(session, case_ref)
    return result.model_dump(mode="json")


@mcp.tool()
async def search_faq(question: str) -> dict:
    """Top 3 Example Verify FAQ entries (English or Arabic) for a question, with their faq_id and score."""
    sessions, embedder = _get_services()
    async with sessions() as session:
        result = await tools.faq_search(session, embedder, question)
    return result.model_dump(mode="json")


@mcp.tool()
async def handoff_to_staff(case_ref: str, reason: str, language: Literal["ar", "en"] = "en") -> dict:
    """Put a case in the staff inbox with a reason. The only tool that writes anything."""
    sessions, _ = _get_services()
    async with sessions() as session:
        await tools.case_status_public(session, case_ref)  # raises if the case does not exist
        result = await tools.create_handoff(session, case_ref, reason, language)
    return result.model_dump(mode="json")


if __name__ == "__main__":
    mcp.run()
