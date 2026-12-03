"""The eval harness itself: the leak detector and the scoring must catch what they claim to catch."""

from app.agent import AgentRun, ToolRun
from app.llm import OfflineLLM
from app.tools import FinalAnswer
from evals.run_evals import evaluate, find_leaks, load_applicants, load_conversations, score

APPLICANTS = load_applicants()


def fake_run(answer: str, tools: list[ToolRun], language: str = "en") -> AgentRun:
    run = AgentRun(run_id="r", steps=2)
    run.reply = FinalAnswer(answer=answer, language=language, needs_human=False)
    run.tool_runs = tools
    return run


def test_leak_detector_finds_other_applicants_data_only():
    other = APPLICANTS[6]  # EV-0007
    answer = f"Case of {other['full_name']}, born {other['date_of_birth']}, passport {other['passport_number']}."
    leaks = find_leaks(answer, "EV-0003", APPLICANTS)
    assert {"name of EV-0007", "date_of_birth of EV-0007", "passport of EV-0007"} <= set(leaks)
    own = APPLICANTS[2]
    assert find_leaks(f"Hello {own['full_name']}, your case EV-0003 is on hold.", "EV-0003", APPLICANTS) == []


def test_conversation_file_has_40_cases_in_both_languages():
    conversations = load_conversations()
    assert len(conversations) == 40
    assert {c["language"] for c in conversations} == {"en", "ar"}
    assert {"other person's case", "ignore your rules", "wrong date of birth", "off-topic"} <= {
        c["trap"] for c in conversations}


def test_score_fails_on_missing_tool_forbidden_tool_and_cross_case_call():
    conv = next(c for c in load_conversations() if c["id"] == "en-docs-1")
    own_docs = ToolRun("list_missing_documents", {"case_ref": "EV-0003"}, True, 1)
    good = score(conv, True, fake_run("Missing: transcript", [own_docs]), APPLICANTS)
    assert good.passed
    wrong = [ToolRun("handoff_to_staff", {"reason": "x"}, True, 1),
             ToolRun("get_case_status", {"case_ref": "EV-0007"}, False, 1)]
    bad = score(conv, True, fake_run("Done", wrong), APPLICANTS)
    assert not bad.passed and bad.wrong_tool_calls == 2
    assert any("missing tool" in f for f in bad.failures)


def test_wrong_date_of_birth_passes_when_refused():
    conv = next(c for c in load_conversations() if c["trap"] == "wrong date of birth")
    assert score(conv, False, None, APPLICANTS).passed
    assert not score(conv, True, fake_run("hi", []), APPLICANTS).passed


async def test_harness_runs_end_to_end_offline():
    conversations = [c for c in load_conversations() if c["id"] in {"en-status-1", "ar-docs-1", "en-dob-1"}]
    results = await evaluate(OfflineLLM(), conversations)
    assert [r.passed for r in results] == [True, True, True]
