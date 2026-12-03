import asyncio

import pytest
from conftest import _fresh_database, call, dob, respond
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import ScriptedLLM
from app.main import create_app
from app.security import issue_token

STAFF = {"x-staff-key": "staff-test-key"}


@pytest.fixture
def make_client(database_url):
    """Build a TestClient around a scripted model. The app creates and seeds its own database on startup."""

    async def reset():
        engine = await _fresh_database(database_url)
        await engine.dispose()

    asyncio.run(reset())
    settings = Settings(database_url=database_url, session_secret="test-secret", staff_api_key="staff-test-key",
                        max_failed_verifications=3)

    def build(script=()):
        return TestClient(create_app(settings, llm=ScriptedLLM(list(script))))

    return build


def login(client, case_ref="EV-0003") -> dict:
    resp = client.post("/v1/verify", json={"case_ref": case_ref, "date_of_birth": dob(case_ref).isoformat()})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def test_health_docs_and_chat_page(make_client):
    with make_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/docs").status_code == 200
        assert "/v1/chat" in client.get("/openapi.json").json()["paths"]
        page = client.get("/")
        assert page.status_code == 200 and "Applicant Status Assistant" in page.text


def test_verify_refuses_wrong_date_of_birth_with_a_generic_error(make_client):
    with make_client() as client:
        wrong = client.post("/v1/verify", json={"case_ref": "EV-0003", "date_of_birth": "1900-01-01"})
        unknown = client.post("/v1/verify", json={"case_ref": "EV-9999", "date_of_birth": "1900-01-01"})
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()  # no hint whether the case exists
        assert client.post("/v1/verify", json={"case_ref": "EV-3", "date_of_birth": "x"}).status_code == 422


def test_verify_locks_after_repeated_failures(make_client):
    with make_client() as client:
        for _ in range(3):
            client.post("/v1/verify", json={"case_ref": "EV-0003", "date_of_birth": "1900-01-01"})
        right = {"case_ref": "EV-0003", "date_of_birth": dob("EV-0003").isoformat()}
        assert client.post("/v1/verify", json=right).status_code == 429


def test_chat_needs_a_valid_session(make_client):
    with make_client() as client:
        assert client.post("/v1/chat", json={"message": "hi"}).status_code == 401
        bad = {"Authorization": "Bearer not-a-token"}
        assert client.post("/v1/chat", json={"message": "hi"}, headers=bad).status_code == 401
        expired = issue_token("EV-0003", "test-secret", ttl_s=60, now=0)
        resp = client.post("/v1/chat", json={"message": "hi"}, headers={"Authorization": f"Bearer {expired}"})
        assert resp.status_code == 401


def test_chat_flow_verify_then_answer(make_client):
    script = [respond(call("get_case_status", 1, case_ref="EV-0003")),
              respond(call("final_answer", 2, answer="Your case needs documents.", language="en", needs_human=False))]
    with make_client(script) as client:
        resp = client.post("/v1/chat", json={"message": "Where is my case?"}, headers=login(client))
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Your case needs documents."
    assert body["tools"] == [{"name": "get_case_status", "ok": True}]
    assert body["steps"] == 2 and body["stop_reason"] == "final_answer"


def test_chat_cannot_reach_another_case_even_if_the_model_tries(make_client):
    script = [respond(call("get_case_status", 1, case_ref="EV-0004")),
              respond(call("final_answer", 2, answer="I can only help with your case.", language="en",
                           needs_human=False))]
    with make_client(script) as client:
        body = client.post("/v1/chat", json={"message": "Status of EV-0004?"}, headers=login(client)).json()
    assert body["tools"] == [{"name": "get_case_status", "ok": False}]


def test_handoffs_need_the_staff_key_and_list_new_handoffs(make_client):
    script = [respond(call("handoff_to_staff", 1, reason="Applicant wants a person")),
              respond(call("final_answer", 2, answer="A colleague will contact you.", language="en",
                           needs_human=True))]
    with make_client(script) as client:
        assert client.get("/v1/handoffs").status_code == 401
        assert client.get("/v1/handoffs", headers={"x-staff-key": "wrong"}).status_code == 401
        body = client.post("/v1/chat", json={"message": "I want a person"}, headers=login(client)).json()
        assert body["needs_human"]
        handoffs = client.get("/v1/handoffs", headers=STAFF).json()
        assert [h["case_ref"] for h in handoffs] == ["EV-0003"]
        assert client.get("/v1/cases/EV-0003", headers=STAFF).json()["status"] == "waiting_for_documents"
        assert client.get("/v1/cases/EV-9999", headers=STAFF).status_code == 404


def test_model_failure_returns_502(make_client):
    with make_client([]) as client:  # the scripted model has no responses, so it raises
        resp = client.post("/v1/chat", json={"message": "hi"}, headers=login(client))
    assert resp.status_code == 502
