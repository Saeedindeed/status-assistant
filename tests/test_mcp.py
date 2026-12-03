"""The MCP server tested through a real MCP client session (in memory, no subprocess)."""

import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from app import mcp_server
from app.rag import HashingEmbedder


@pytest.fixture
def server(sessions):
    mcp_server.configure(sessions, HashingEmbedder())
    yield mcp_server.mcp
    mcp_server._services.clear()


async def call(server, name: str, args: dict) -> dict:
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool(name, args)
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


async def test_tools_are_registered(server):
    async with create_connected_server_and_client_session(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"get_case_status", "list_missing_documents", "search_faq", "handoff_to_staff"}
    assert tools["get_case_status"].inputSchema["required"] == ["case_ref"]


async def test_get_case_status_over_mcp_has_no_personal_data(server):
    data = await call(server, "get_case_status", {"case_ref": "EV-0012"})
    assert data["case_ref"] == "EV-0012" and data["status"] == "sent_to_university"
    assert not {"full_name", "date_of_birth", "passport_number", "email"} & set(data)


async def test_search_faq_and_handoff_over_mcp(server):
    data = await call(server, "search_faq", {"question": "How long does verification take?"})
    assert data["results"][0]["faq_id"] == "faq-12"
    data = await call(server, "handoff_to_staff", {"case_ref": "EV-0012", "reason": "Staff copilot test"})
    assert data["status"] == "queued for staff"


async def test_unknown_case_is_an_error(server):
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool("get_case_status", {"case_ref": "EV-9999"})
    assert result.isError
