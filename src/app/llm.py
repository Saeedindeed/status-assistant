"""One small interface for tool-calling chat models, so the agent does not depend on a provider.

- OpenAICompatLLM: any OpenAI-compatible Chat Completions API (OpenAI, OpenRouter, vLLM, Ollama).
- AnthropicLLM: the Anthropic Messages API.
- ScriptedLLM: replays fixed responses; tests use it to drive the agent loop step by step.
- OfflineLLM: a rule-based stand-in so the web demo and the eval harness run with no API key.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # set on assistant messages
    tool_call_id: str = ""  # set on tool messages: which call this result answers


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage


class LLM(Protocol):
    name: str

    async def complete(self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]) -> LLMResponse: ...


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    """Tool arguments arrive as JSON text. Bad JSON is kept so validation can report it back to the model."""
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_unparseable": raw}
    return value if isinstance(value, dict) else {"_value": value}


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str | None = None, client: Any | None = None) -> None:
        if not model:
            raise ValueError("set LLM_MODEL")
        if client is None:
            import openai

            client = openai.AsyncOpenAI(base_url=base_url, max_retries=2, timeout=60)
        self.client, self.model = client, model
        self.name = f"openai:{model}"

    @staticmethod
    def to_wire(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    entry["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                        for c in m.tool_calls
                    ]
                wire.append(entry)
            elif m.role == "tool":
                wire.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            else:
                wire.append({"role": "user", "content": m.content})
        return wire

    async def complete(self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=self.to_wire(system, messages),
            tools=[{"type": "function", "function": t} for t in tools],
            tool_choice="required",  # the model must call a tool; final_answer is a tool too
            temperature=0,
        )
        msg = resp.choices[0].message
        calls = [ToolCall(c.id, c.function.name, _parse_arguments(c.function.arguments)) for c in msg.tool_calls or []]
        usage = Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else Usage()
        return LLMResponse(msg.content or "", calls, usage)


class AnthropicLLM:
    def __init__(self, model: str, client: Any | None = None, max_tokens: int = 1024) -> None:
        if not model:
            raise ValueError("set LLM_MODEL")
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic()
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.name = f"anthropic:{model}"

    @staticmethod
    def to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.tool_calls]
                wire.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                # Anthropic carries tool results inside a user turn; results of one turn share that user turn.
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            else:
                wire.append({"role": "user", "content": m.content})
        return wire

    async def complete(self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        resp = await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=self.to_wire(messages),
            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                   for t in tools],
            tool_choice={"type": "any"},
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls, Usage(resp.usage.input_tokens, resp.usage.output_tokens))


class ScriptedLLM:
    """Returns the responses it was given, one per call. It tests the loop, not a model."""

    name = "scripted"

    def __init__(self, script: list[LLMResponse]) -> None:
        self.script = list(script)
        self.seen: list[list[Message]] = []  # the messages of every call, for assertions

    async def complete(self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        self.seen.append(list(messages))
        if not self.script:
            raise RuntimeError("ScriptedLLM has no responses left")
        return self.script.pop(0)


def is_arabic(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum("؀" <= ch <= "ۿ" for ch in letters) / len(letters) > 0.3


class OfflineLLM:
    """A keyword-driven stand-in for a model. Not intelligent: it lets you click through the app with no key.

    It reads the session's case reference from the system prompt, picks one tool from keywords in the last
    user message, then answers with what the tool returned.
    """

    name = "offline (rule-based)"
    _DOCS = ("document", "missing", "upload", "مستند", "ناقص", "اوراق", "أوراق")
    _HUMAN = ("human", "person", "staff", "agent", "complain", "موظف", "شخص", "شكوى")
    _FAQ = ("fee", "pay", "cost", "how long", "consent", "رسوم", "دفع", "كم", "موافقة", "مدة")

    async def complete(self, system: str, messages: Sequence[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        user = next(m.content for m in reversed(messages) if m.role == "user")
        low = user.lower()
        lang = "ar" if is_arabic(user) else "en"
        match = re.search(r"EV-\d{4}", system)
        case_ref = match.group(0) if match else ""
        last_tool = messages[-1] if messages and messages[-1].role == "tool" else None

        def call(name: str, **args: Any) -> LLMResponse:
            return LLMResponse("", [ToolCall(f"offline-{len(messages)}", name, args)], Usage(len(system) // 4, 30))

        if last_tool is None:
            if any(w in low for w in self._HUMAN):
                return call("handoff_to_staff", reason="The applicant asked to speak to a person.")
            if any(w in low for w in self._DOCS):
                return call("list_missing_documents", case_ref=case_ref)
            if any(w in low for w in self._FAQ):
                return call("search_faq", question=user[:300])
            return call("get_case_status", case_ref=case_ref)

        data = json.loads(last_tool.content)
        if "results" in data and data["results"]:
            answer = re.sub(r"</?untrusted_data>", "", data["results"][0]["answer"])
        elif "missing" in data:
            labels = [d["label"][lang] for d in data["missing"]]
            none = "لا توجد مستندات ناقصة." if lang == "ar" else "No documents are missing."
            answer = ("، ".join(labels) if lang == "ar" else ", ".join(labels)) if labels else none
        elif "handoff_id" in data:
            answer = ("أضفت طلبك إلى قائمة المتابعة التجريبية." if lang == "ar"
                      else "I added your request to the demo staff queue.")
        elif "next_step" in data:
            answer = f"{data['description'][lang]} {data['next_step'][lang]}"
        else:
            answer = "عذراً، لم أستطع المساعدة." if lang == "ar" else "Sorry, I could not help with that."
        return call("final_answer", answer=answer, language=lang, needs_human="handoff_id" in data)


def build_llm(provider: str, model: str = "", base_url: str | None = None) -> LLM:
    if provider == "openai":
        return OpenAICompatLLM(model, base_url=base_url)
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "fake":
        return OfflineLLM()
    raise ValueError(f"unknown LLM_PROVIDER {provider!r} (fake | openai | anthropic)")
