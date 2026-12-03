"""The provider adapters, tested with fake clients: wire format in, parsed tool calls out. No network."""

from types import SimpleNamespace as NS

from app.llm import AnthropicLLM, Message, OpenAICompatLLM, ToolCall, is_arabic

CONVERSATION = [
    Message("user", "Where is my case?"),
    Message("assistant", "", tool_calls=[ToolCall("c1", "get_case_status", {"case_ref": "EV-0003"})]),
    Message("tool", '{"status": "received"}', tool_call_id="c1"),
]
TOOL = {"name": "get_case_status", "description": "d", "parameters": {"type": "object", "properties": {}}}


class FakeOpenAI:
    def __init__(self, arguments: str):
        self.sent = None
        reply = NS(content=None, tool_calls=[NS(id="c2", function=NS(name="final_answer", arguments=arguments))])
        self.response = NS(choices=[NS(message=reply)], usage=NS(prompt_tokens=50, completion_tokens=7))
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kwargs):
        self.sent = kwargs
        return self.response


async def test_openai_adapter_sends_tools_and_parses_calls():
    client = FakeOpenAI('{"answer": "ok", "language": "en", "needs_human": false}')
    resp = await OpenAICompatLLM("m", client=client).complete("system", CONVERSATION, [TOOL])
    assert client.sent["tool_choice"] == "required"
    assert client.sent["tools"] == [{"type": "function", "function": TOOL}]
    wire = client.sent["messages"]
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool"]
    assert wire[2]["tool_calls"][0]["function"]["arguments"] == '{"case_ref": "EV-0003"}'
    assert resp.tool_calls[0].args == {"answer": "ok", "language": "en", "needs_human": False}
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (50, 7)


async def test_openai_adapter_keeps_bad_json_for_validation():
    resp = await OpenAICompatLLM("m", client=FakeOpenAI("{not json")).complete("s", CONVERSATION, [TOOL])
    assert resp.tool_calls[0].args == {"_unparseable": "{not json"}


async def test_anthropic_adapter_wire_format():
    sent = {}

    async def create(**kwargs):
        sent.update(kwargs)
        block = NS(type="tool_use", id="t1", name="final_answer", input={"answer": "ok"})
        return NS(content=[block], usage=NS(input_tokens=40, output_tokens=5))

    llm = AnthropicLLM("m", client=NS(messages=NS(create=create)))
    resp = await llm.complete("system", CONVERSATION, [TOOL])
    assert sent["system"] == "system" and sent["tool_choice"] == {"type": "any"}
    assert sent["tools"][0]["input_schema"] == TOOL["parameters"]
    assert sent["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "c1", "content": '{"status": "received"}'}]}
    assert resp.tool_calls[0].name == "final_answer"


def test_is_arabic():
    assert is_arabic("وين وصل ملفي؟")
    assert is_arabic("ملفي EV-0003 وين؟")
    assert not is_arabic("Where is my case?")
