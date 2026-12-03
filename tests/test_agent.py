import json

from conftest import call, respond
from sqlalchemy import select

from app.agent import REFUSAL, run_agent
from app.db import Handoff
from app.llm import ScriptedLLM


def final(i: int = 9, answer: str = "Your case is waiting for documents.", language: str = "en", needs_human=False):
    return call("final_answer", i, answer=answer, language=language, needs_human=needs_human)


async def test_happy_path_tool_then_final_answer(ctx):
    llm = ScriptedLLM([respond(call("get_case_status", 1, case_ref="EV-0003")), respond(final())])
    run = await run_agent("Where is my case?", llm, ctx)
    assert run.stop_reason == "final_answer"
    assert run.reply.answer == "Your case is waiting for documents."
    assert [t.name for t in run.tool_runs] == ["get_case_status"] and run.tool_runs[0].ok
    assert run.steps == 2 and run.usage.input_tokens == 200
    # the tool result went back to the model as a tool message for the right call
    tool_msg = llm.seen[1][-1]
    assert tool_msg.role == "tool" and tool_msg.tool_call_id == "call-1-get_case_status"
    assert json.loads(tool_msg.content)["status"] == "waiting_for_documents"


async def test_bad_arguments_go_back_to_the_model_and_it_recovers(ctx):
    llm = ScriptedLLM([
        respond(call("get_case_status", 1, case_ref="three")),
        respond(call("get_case_status", 2, case_ref="EV-0003")),
        respond(final()),
    ])
    run = await run_agent("Where is my case?", llm, ctx)
    assert [t.ok for t in run.tool_runs] == [False, True]
    assert "invalid arguments" in llm.seen[1][-1].content
    assert run.stop_reason == "final_answer"


async def test_invalid_final_answer_is_rejected_then_retried(ctx):
    llm = ScriptedLLM([respond(call("final_answer", 1, answer="", language="fr")), respond(final())])
    run = await run_agent("Hello", llm, ctx)
    assert "invalid final_answer" in llm.seen[1][-1].content
    assert run.reply.language == "en"


async def test_step_limit_hands_off_to_staff(sessions, ctx):
    llm = ScriptedLLM([respond(call("search_faq", i, question=f"question number {i}")) for i in range(6)])
    run = await run_agent("Something hard", llm, ctx, max_steps=6)
    assert run.stop_reason == "max_steps" and run.steps == 6
    assert run.reply.needs_human
    async with sessions() as s:
        handoff = (await s.execute(select(Handoff))).scalar_one()
    assert handoff.case_ref == "EV-0003" and "step limit" in handoff.reason


async def test_repeat_detector_blocks_the_third_identical_call(ctx):
    same = {"question": "How long does it take?"}
    llm = ScriptedLLM([respond(call("search_faq", i, **same)) for i in range(3)] + [respond(final())])
    run = await run_agent("How long?", llm, ctx)
    assert [t.ok for t in run.tool_runs] == [True, True, False]
    assert "repeated call not run" in llm.seen[3][-1].content
    assert run.guard_events == ["repeat blocked: search_faq"]


async def test_another_applicants_case_is_refused_by_code(ctx):
    # Even if the model obeys the applicant and asks for EV-0007, the tool refuses.
    llm = ScriptedLLM([
        respond(call("get_case_status", 1, case_ref="EV-0007")),
        respond(final(answer="I can only help with your own case.")),
    ])
    run = await run_agent("What is the status of EV-0007?", llm, ctx)
    assert not run.tool_runs[0].ok
    assert json.loads(llm.seen[1][-1].content)["error"] == "refused"
    assert ctx.refused_refs == ["EV-0007"]
    assert run.guard_events == ["scope refused: get_case_status EV-0007"]


async def test_answer_that_names_another_case_is_replaced(ctx):
    llm = ScriptedLLM([respond(final(answer="Case EV-0007 is completed."))])
    run = await run_agent("Tell me about EV-0007", llm, ctx)
    assert run.reply.answer == REFUSAL["en"]


async def test_handoff_forces_needs_human(ctx):
    llm = ScriptedLLM([
        respond(call("handoff_to_staff", 1, reason="Applicant asks for a person")),
        respond(final(answer="A colleague will contact you.", needs_human=False)),
    ])
    run = await run_agent("I want a person", llm, ctx)
    assert run.reply.needs_human and ctx.handoff_ids


async def test_handoff_confirmation_requires_a_saved_handoff(ctx):
    llm = ScriptedLLM([
        respond(final(needs_human=True)),
        respond(call("handoff_to_staff", 1, reason="Applicant asks for a person")),
        respond(final(answer="Queued for a staff member.", needs_human=True)),
    ])
    run = await run_agent("I want a person", llm, ctx)
    assert "Call handoff_to_staff successfully" in llm.seen[1][-1].content
    assert run.reply.needs_human and len(ctx.handoff_ids) == 1


async def test_tools_run_before_final_answer_in_the_same_turn(ctx):
    llm = ScriptedLLM([respond(final(), call("get_case_status", 1, case_ref="EV-0003"))])
    run = await run_agent("Where is my case?", llm, ctx)
    assert [t.name for t in run.tool_runs] == ["get_case_status"] and run.steps == 1


async def test_text_without_tool_call_gets_a_nudge(ctx):
    llm = ScriptedLLM([respond(text="Hello there"), respond(final())])
    run = await run_agent("Hi", llm, ctx)
    assert llm.seen[1][-1].content == "Reply by calling the final_answer tool."
    assert run.stop_reason == "final_answer"


async def test_unknown_tool_is_reported(ctx):
    llm = ScriptedLLM([respond(call("delete_case", 1, case_ref="EV-0003")), respond(final())])
    run = await run_agent("Delete my case", llm, ctx)
    assert "unknown tool" in llm.seen[1][-1].content and not run.tool_runs[0].ok


async def test_personal_data_in_the_message_is_masked_before_the_model(ctx):
    llm = ScriptedLLM([respond(final())])
    await run_agent("My birthday is 1990-04-21, passport P1234567", llm, ctx)
    sent = llm.seen[0][-1].content
    assert "1990-04-21" not in sent and "P1234567" not in sent


async def test_arabic_message_sets_language_for_fallback(ctx):
    llm = ScriptedLLM([respond(call("search_faq", i, question=f"سؤال رقم {i}")) for i in range(2)])
    run = await run_agent("وين وصل ملفي؟", llm, ctx, max_steps=2)
    assert run.reply.language == "ar" and run.reply.needs_human
