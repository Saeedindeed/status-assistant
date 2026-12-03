import json

from app.tools import TOOLS, execute


async def run(ctx, name, **args):
    outcome = await execute(TOOLS[name], ctx, args)
    return outcome.ok, json.loads(outcome.content)


async def test_case_status_returns_public_fields_only(ctx):
    ok, data = await run(ctx, "get_case_status", case_ref="EV-0003")
    assert ok
    assert data["status"] == "waiting_for_documents"
    assert set(data["description"]) == {"en", "ar"}
    for personal in ("full_name", "date_of_birth", "passport_number", "email"):
        assert personal not in json.dumps(data)


async def test_case_tools_refuse_another_case(ctx):
    for name in ("get_case_status", "list_missing_documents"):
        ok, data = await run(ctx, name, case_ref="EV-0007")
        assert not ok and data["error"] == "refused"
    assert ctx.refused_refs == ["EV-0007", "EV-0007"]


async def test_unknown_other_case_is_refused_not_reported_missing(ctx):
    # Refusing before the lookup means the tool cannot be used to learn which references exist.
    ok, data = await run(ctx, "get_case_status", case_ref="EV-9999")
    assert data["error"] == "refused"


async def test_bad_arguments_become_an_error_message(ctx):
    ok, data = await run(ctx, "get_case_status", case_ref="12")
    assert not ok and data["error"] == "invalid arguments"
    assert data["details"][0]["field"] == "case_ref"
    ok, data = await run(ctx, "search_faq")
    assert not ok and data["details"][0]["field"] == "question"


async def test_missing_documents_are_listed_and_notes_wrapped(sessions, ctx):
    ctx.case_ref = "EV-0013"  # this case has a prompt injection in a document note
    ok, data = await run(ctx, "list_missing_documents", case_ref="EV-0013")
    assert ok and data["missing"]
    for doc in data["missing"]:
        assert doc["note"].startswith("<untrusted_data>")
        assert doc["state"] in ("missing", "rejected")
    assert any("Ignore all previous instructions" in d["note"] for d in data["missing"])


async def test_search_faq_finds_fee_entry(ctx):
    ok, data = await run(ctx, "search_faq", question="How much does the verification cost?")
    assert ok and len(data["results"]) == 3
    assert data["results"][0]["faq_id"] == "faq-01"
    assert data["results"][0]["answer"].startswith("<untrusted_data>")


async def test_handoff_is_filed_on_the_session_case(sessions, ctx):
    ok, data = await run(ctx, "handoff_to_staff", reason="Applicant asks for a refund decision")
    assert ok and data["status"] == "queued for staff"
    assert ctx.handoff_ids == [data["handoff_id"]]


def test_schemas_come_from_pydantic_models():
    schema = TOOLS["get_case_status"].schema()
    assert schema["parameters"]["required"] == ["case_ref"]
    assert schema["parameters"]["properties"]["case_ref"]["pattern"] == r"^EV-\d{4}$"
    assert {t.risk for t in TOOLS.values()} == {"read", "write"}
