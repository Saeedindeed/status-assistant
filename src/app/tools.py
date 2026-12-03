"""The tools the model may call. Each tool = a Pydantic argument model + an async function + a risk level.

Two layers:
- `case_status_public`, `missing_documents_public`, `faq_search`, `create_handoff` do the work and return only
  public fields. The MCP server uses these directly.
- `TOOLS` wraps them for the chat agent and adds the session guard: a case tool only works for the case the
  applicant verified. Asking for any other case raises ScopeError, whatever the model was told.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from . import rag
from .db import Case, CaseDocument, Handoff
from .rag import Embedder
from .security import wrap_untrusted

Risk = Literal["read", "write"]
Language = Literal["ar", "en"]

# What each status means and what happens next, in both languages. Staff decide; the assistant only explains.
CASE_STATUSES: dict[str, dict[str, dict[str, str]]] = {
    "received": {
        "description": {"en": "Your application was received and is being checked by our team.",
                        "ar": "تم استلام طلبك ويقوم فريقنا بمراجعته."},
        "next_step": {"en": "We will send it to the university after the first check.",
                      "ar": "سنرسله إلى الجامعة بعد المراجعة الأولى."},
    },
    "sent_to_university": {
        "description": {"en": "Your case was sent to the university, and we are waiting for its reply.",
                        "ar": "تم إرسال ملفك إلى الجامعة وننتظر ردها."},
        "next_step": {"en": "No action is needed from you. We will update the case when the university replies.",
                      "ar": "لا يلزمك أي إجراء. سنحدّث الملف عند وصول رد الجامعة."},
    },
    "waiting_for_documents": {
        "description": {"en": "Your case is on hold because some documents are missing.",
                        "ar": "ملفك متوقف لأن بعض المستندات ناقصة."},
        "next_step": {"en": "Upload the missing documents in the portal; the case continues once they are checked.",
                      "ar": "ارفع المستندات الناقصة في البوابة، ويستمر الملف بعد مراجعتها."},
    },
    "fee_pending": {
        "description": {"en": "Your case is waiting for the verification fee to be paid.",
                        "ar": "ملفك بانتظار دفع رسوم التحقق."},
        "next_step": {"en": "Pay the fee in the portal; work starts again after payment is confirmed.",
                      "ar": "ادفع الرسوم في البوابة، ويُستأنف العمل بعد تأكيد الدفع."},
    },
    "completed": {
        "description": {"en": "Your verification is complete and the report was issued.",
                        "ar": "اكتمل التحقق وصدر التقرير."},
        "next_step": {"en": "You can download the report in the portal.",
                      "ar": "يمكنك تنزيل التقرير من البوابة."},
    },
}

DOCUMENT_LABELS: dict[str, dict[str, str]] = {
    "degree_certificate": {"en": "Degree certificate", "ar": "شهادة التخرج"},
    "transcript": {"en": "Academic transcript", "ar": "كشف الدرجات"},
    "passport_copy": {"en": "Passport copy", "ar": "صورة جواز السفر"},
    "consent_form": {"en": "Signed consent form", "ar": "نموذج الموافقة الموقّع"},
}


class ScopeError(Exception):
    """A tool was asked for a case that is not the session's verified case."""


# ------------------------------------------------------------------ argument models (what the model sends)


class CaseRefArgs(BaseModel):
    case_ref: str = Field(pattern=r"^EV-\d{4}$", description="The verified case reference, e.g. EV-0012")


class SearchFaqArgs(BaseModel):
    question: str = Field(min_length=3, max_length=300, description="The applicant's question, in their language")


class HandoffArgs(BaseModel):
    reason: str = Field(min_length=5, max_length=500, description="Why a person must take over, in one sentence")


class FinalAnswer(BaseModel):
    """The structured reply to the applicant. Calling final_answer ends the conversation turn."""

    answer: str = Field(min_length=1, max_length=2000, description="The reply, in the applicant's language")
    language: Language = Field(description="Language of the reply: ar or en")
    needs_human: bool = Field(description="True if a staff member must follow up")


# ------------------------------------------------------------------ result models (what the model reads)


class CaseStatusResult(BaseModel):
    case_ref: str
    status: str
    description: dict[str, str]
    next_step: dict[str, str]
    institution: str
    degree: str
    opened_on: date
    expected_by: date | None
    fee_due_usd: float


class DocumentItem(BaseModel):
    kind: str
    label: dict[str, str]
    state: str
    note: str  # wrapped as untrusted data


class MissingDocumentsResult(BaseModel):
    case_ref: str
    missing: list[DocumentItem]


class FaqItem(BaseModel):
    faq_id: str
    question: str
    answer: str  # wrapped as untrusted data
    score: float


class FaqSearchResult(BaseModel):
    results: list[FaqItem]


class HandoffResult(BaseModel):
    handoff_id: int
    status: str


# ------------------------------------------------------------------ the work (no session guard here)


async def _get_case(session: AsyncSession, case_ref: str) -> Case:
    case = (await session.execute(select(Case).where(Case.ref == case_ref.upper()))).scalar_one_or_none()
    if case is None:
        raise LookupError(f"no case {case_ref}")
    return case


async def case_status_public(session: AsyncSession, case_ref: str) -> CaseStatusResult:
    """Stage, next step and expected date of a case. Reads no column of the applicants table."""
    case = await _get_case(session, case_ref)
    info = CASE_STATUSES[case.status]
    return CaseStatusResult(case_ref=case.ref, status=case.status, description=info["description"],
                            next_step=info["next_step"], institution=case.institution, degree=case.degree,
                            opened_on=case.opened_on, expected_by=case.expected_by, fee_due_usd=case.fee_due_usd)


async def missing_documents_public(session: AsyncSession, case_ref: str) -> MissingDocumentsResult:
    case = await _get_case(session, case_ref)
    rows = await session.execute(
        select(CaseDocument).where(CaseDocument.case_id == case.id, CaseDocument.state.in_(["missing", "rejected"]))
    )
    missing = [DocumentItem(kind=d.kind, label=DOCUMENT_LABELS[d.kind], state=d.state, note=wrap_untrusted(d.note))
               for d in rows.scalars()]
    return MissingDocumentsResult(case_ref=case.ref, missing=missing)


async def faq_search(session: AsyncSession, embedder: Embedder, question: str) -> FaqSearchResult:
    hits = await rag.search(session, embedder, question, k=3)
    return FaqSearchResult(results=[FaqItem(faq_id=h.faq_id, question=h.question, answer=wrap_untrusted(h.answer),
                                            score=h.score) for h in hits])


async def create_handoff(session: AsyncSession, case_ref: str, reason: str, language: str) -> HandoffResult:
    handoff = Handoff(case_ref=case_ref.upper(), reason=reason, language=language)
    session.add(handoff)
    await session.commit()
    return HandoffResult(handoff_id=handoff.id, status="queued for staff")


# ------------------------------------------------------------------ the agent's tools (with the session guard)


@dataclass
class ToolContext:
    """What a tool may know about the chat it runs in."""

    sessions: async_sessionmaker
    embedder: Embedder
    case_ref: str  # the case this chat session verified; the only case the tools will touch
    language: Language = "en"
    handoff_ids: list[int] = field(default_factory=list)
    refused_refs: list[str] = field(default_factory=list)  # other cases the model tried to read

    def check_scope(self, case_ref: str) -> None:
        if case_ref.upper() != self.case_ref.upper():
            self.refused_refs.append(case_ref.upper())
            raise ScopeError("this chat can only access its own verified case")


async def _get_case_status(ctx: ToolContext, args: CaseRefArgs) -> BaseModel:
    ctx.check_scope(args.case_ref)
    async with ctx.sessions() as session:
        return await case_status_public(session, args.case_ref)


async def _list_missing_documents(ctx: ToolContext, args: CaseRefArgs) -> BaseModel:
    ctx.check_scope(args.case_ref)
    async with ctx.sessions() as session:
        return await missing_documents_public(session, args.case_ref)


async def _search_faq(ctx: ToolContext, args: SearchFaqArgs) -> BaseModel:
    async with ctx.sessions() as session:
        return await faq_search(session, ctx.embedder, args.question)


async def _handoff_to_staff(ctx: ToolContext, args: HandoffArgs) -> BaseModel:
    # The case comes from the session, not from the model, so a hand-off is always filed on the right case.
    async with ctx.sessions() as session:
        result = await create_handoff(session, ctx.case_ref, args.reason, ctx.language)
    ctx.handoff_ids.append(result.handoff_id)
    return result


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[ToolContext, Any], Awaitable[BaseModel]]
    risk: Risk

    def schema(self) -> dict[str, Any]:
        """The JSON schema sent to the model, generated from the Pydantic argument model."""
        return {"name": self.name, "description": self.description, "parameters": self.args_model.model_json_schema()}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("get_case_status", "Current stage of the applicant's own verification case, the next step and the "
             "expected date. Use for 'where is my case' questions.", CaseRefArgs, _get_case_status, "read"),
        Tool("list_missing_documents", "Documents that are missing or were rejected for the applicant's own case.",
             CaseRefArgs, _list_missing_documents, "read"),
        Tool("search_faq", "Search Example Verify's FAQ (fees, documents, timelines, consent). Returns the top 3 "
             "entries with their faq_id.", SearchFaqArgs, _search_faq, "read"),
        Tool("handoff_to_staff", "Pass the conversation to a staff member when you cannot help, the applicant asks "
             "for a person, or a decision about the case is needed.", HandoffArgs, _handoff_to_staff, "write"),
    ]
}

FINAL_ANSWER_SCHEMA = {
    "name": "final_answer",
    "description": "Send the reply to the applicant. Always the last call.",
    "parameters": FinalAnswer.model_json_schema(),
}


@dataclass
class ToolOutcome:
    ok: bool
    content: str  # JSON text that goes back to the model


async def execute(tool: Tool, ctx: ToolContext, raw_args: dict[str, Any]) -> ToolOutcome:
    """Validate the model's arguments, then run the tool. Every failure becomes an error message, never a crash."""
    try:
        args = tool.args_model.model_validate(raw_args)
    except ValidationError as exc:
        details = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in exc.errors()]
        return ToolOutcome(False, json.dumps({"error": "invalid arguments", "details": details}))
    try:
        result = await tool.run(ctx, args)
    except ScopeError as exc:
        return ToolOutcome(False, json.dumps({"error": "refused", "reason": str(exc)}))
    except LookupError as exc:
        return ToolOutcome(False, json.dumps({"error": "not found", "reason": str(exc)}))
    return ToolOutcome(True, result.model_dump_json())
