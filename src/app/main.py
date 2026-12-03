"""The FastAPI app: routes, request/response models, and startup.

    uv run uvicorn app.main:app --reload       # then open http://localhost:8000 (chat) or /docs (API)

Request lifecycle of a chat message: Bearer token -> case reference (security.read_token) -> agent loop
(agent.run_agent) limited to that case -> structured answer + a log line with steps, tokens and latency.
"""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from . import rag, seed
from .agent import run_agent
from .config import Settings, get_settings
from .db import ConversationLog, Handoff, create_schema, make_engine, make_sessionmaker
from .llm import LLM, Message, build_llm
from .rag import Embedder
from .security import FailedAttempts, InvalidToken, issue_token, mask_personal_data, read_token, verify_identity
from .tools import CaseStatusResult, ToolContext, case_status_public

log = logging.getLogger("status_assistant")


@dataclass
class Services:
    """Everything a request handler needs, built once at startup."""

    settings: Settings
    sessions: async_sessionmaker
    llm: LLM
    embedder: Embedder
    attempts: FailedAttempts


# ------------------------------------------------------------------ request and response models


class VerifyRequest(BaseModel):
    case_ref: str = Field(pattern=r"^[Ee][Vv]-\d{4}$", examples=["EV-0012"])
    date_of_birth: date = Field(examples=["1990-04-21"])


class VerifyResponse(BaseModel):
    token: str
    case_ref: str
    expires_in_s: int


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class ToolRunOut(BaseModel):
    name: str
    ok: bool


class ChatResponse(BaseModel):
    answer: str
    language: Literal["ar", "en"]
    needs_human: bool
    tools: list[ToolRunOut]
    steps: int
    stop_reason: str
    run_id: str
    latency_ms: float


class HandoffOut(BaseModel):
    id: int
    case_ref: str
    reason: str
    language: str
    status: str
    created_at: datetime


# ------------------------------------------------------------------ dependencies


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def session_case(services: ServicesDep, authorization: Annotated[str, Header()] = "") -> str:
    """The case reference of a valid `Authorization: Bearer <token>` header, or 401."""
    token = authorization.removeprefix("Bearer ").strip()
    try:
        return read_token(token, services.settings.session_secret)
    except InvalidToken as exc:
        raise HTTPException(401, "verify your identity first (session missing or expired)") from exc


def require_staff(services: ServicesDep, x_staff_key: Annotated[str, Header()] = "") -> None:
    if not hmac.compare_digest(x_staff_key, services.settings.staff_api_key):
        raise HTTPException(401, "staff key required")


# ------------------------------------------------------------------ the app


def create_app(settings: Settings | None = None, llm: LLM | None = None, embedder: Embedder | None = None) -> FastAPI:
    """Build the app. Tests pass their own settings and a scripted model; production uses the environment."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(settings.database_url)
        sessions = make_sessionmaker(engine)
        emb = embedder or rag.build_embedder(settings.embedder, settings.embed_model, settings.embed_base_url)
        if settings.auto_setup:
            await create_schema(engine)
            if await seed.is_empty(sessions):
                await seed.seed(sessions, emb, settings.data_dir, settings.faq_source)
        app.state.services = Services(
            settings=settings,
            sessions=sessions,
            llm=llm or build_llm(settings.llm_provider, settings.llm_model, settings.llm_base_url),
            embedder=emb,
            attempts=FailedAttempts(settings.max_failed_verifications, settings.lockout_s),
        )
        yield
        await engine.dispose()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app = FastAPI(title="Applicant Status Assistant", version="0.1.0", lifespan=lifespan,
                  description="Answers applicants' questions about their verification case, in Arabic and English. "
                              "All data is synthetic.")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/verify")
    async def verify(body: VerifyRequest, services: ServicesDep) -> VerifyResponse:
        """Case reference + date of birth -> a short-lived session token for that one case."""
        ref = body.case_ref.upper()
        if services.attempts.is_locked(ref):
            raise HTTPException(429, "too many failed attempts; try again later")
        async with services.sessions() as session:
            ok = await verify_identity(session, ref, body.date_of_birth)
        if not ok:
            services.attempts.record_failure(ref)
            raise HTTPException(401, "case reference or date of birth is not correct")
        services.attempts.reset(ref)
        ttl = services.settings.session_ttl_s
        return VerifyResponse(token=issue_token(ref, services.settings.session_secret, ttl), case_ref=ref,
                              expires_in_s=ttl)

    @app.post("/v1/chat")
    async def chat(body: ChatRequest, services: ServicesDep,
                   case_ref: Annotated[str, Depends(session_case)]) -> ChatResponse:
        ctx = ToolContext(sessions=services.sessions, embedder=services.embedder, case_ref=case_ref)
        history = [Message(t.role, mask_personal_data(t.content)) for t in body.history]
        try:
            run = await run_agent(body.message, services.llm, ctx, history, max_steps=services.settings.max_steps)
        except Exception as exc:  # the model API failed (network, quota): say so instead of a bare 500
            log.exception("model call failed")
            raise HTTPException(502, "the assistant is unavailable right now, please try again") from exc

        tools = [{"name": t.name, "ok": t.ok} for t in run.tool_runs]
        cost_usd = (run.usage.input_tokens * services.settings.price_input_per_mtok
                    + run.usage.output_tokens * services.settings.price_output_per_mtok) / 1_000_000
        async with services.sessions() as session:
            session.add(ConversationLog(
                run_id=run.run_id, case_ref=case_ref, tools=tools, steps=run.steps, stop_reason=run.stop_reason,
                needs_human=run.reply.needs_human, language=run.reply.language,
                input_tokens=run.usage.input_tokens, output_tokens=run.usage.output_tokens,
                latency_ms=run.latency_ms))
            await session.commit()
        # One JSON line per conversation: CloudWatch metric filters turn these fields into metrics and alarms.
        log.info(json.dumps({"event": "chat", "run_id": run.run_id, "case_ref": case_ref, "steps": run.steps,
                             "tools": [t["name"] for t in tools], "stop_reason": run.stop_reason,
                             "needs_human": run.reply.needs_human, "input_tokens": run.usage.input_tokens,
                             "output_tokens": run.usage.output_tokens, "cost_usd": round(cost_usd, 6),
                             "latency_ms": run.latency_ms,
                             "guard_events": run.guard_events}))
        return ChatResponse(answer=run.reply.answer, language=run.reply.language, needs_human=run.reply.needs_human,
                            tools=[ToolRunOut(**t) for t in tools], steps=run.steps, stop_reason=run.stop_reason,
                            run_id=run.run_id, latency_ms=run.latency_ms)

    @app.get("/v1/handoffs", dependencies=[Depends(require_staff)])
    async def list_handoffs(services: ServicesDep, status: Literal["open", "closed"] = "open") -> list[HandoffOut]:
        """Staff inbox: conversations the assistant passed to a person, newest first."""
        async with services.sessions() as session:
            rows = await session.execute(
                select(Handoff).where(Handoff.status == status).order_by(Handoff.created_at.desc()).limit(100))
            return [HandoffOut.model_validate(h, from_attributes=True) for h in rows.scalars()]

    @app.get("/v1/cases/{case_ref}", dependencies=[Depends(require_staff)])
    async def get_case(case_ref: str, services: ServicesDep) -> CaseStatusResult:
        """Staff view of a case status (the same public fields the assistant sees)."""
        async with services.sessions() as session:
            try:
                return await case_status_public(session, case_ref)
            except LookupError as exc:
                raise HTTPException(404, "case not found") from exc

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(settings.web_dir / "index.html")

    app.mount("/static", StaticFiles(directory=settings.web_dir), name="static")
    return app


app = create_app()
