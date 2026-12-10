"""In-process async LangGraph orchestrator bridging Ollama Gateway and Rintis MCP tools."""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from config import (
    AGENT_RECURSION_LIMIT,
    AGENT_TEMPERATURE,
    GATEWAY_API_KEY,
    GATEWAY_BASE_URL,
    GATEWAY_MODEL,
    MCP_SERVER_URL,
)
from prompts import SYSTEM_PROMPT

THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

DEEP_THINKING_KEYWORDS = (
    "abstrak",
    "abstract",
    "ide",
    "idea",
    "gap",
    "novel",
    "kebaharuan",
    "brainstorm",
    "generate",
    "usulan",
    "topik baru",
    "judul baru",
    "bandingkan",
    "compare",
    "analisis",
    "analyze",
    "mengapa",
    "kenapa",
    "why",
    "kombinasi",
    "combine",
    "strategi",
    "perbedaan",
)


def should_enable_thinking(message: str, override: bool | None = None) -> tuple[bool, str]:
    """Automatically decide whether Qwen3.5 thinking mode should be enabled for a query."""
    if override is not None:
        return override, ("forced_on" if override else "forced_off")

    text = message.strip()
    lowered = text.lower()
    if len(text) >= 220 or len(text.split()) >= 35:
        return True, "auto:long_or_abstract_query"

    for kw in DEEP_THINKING_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", lowered):
            return True, f"auto:keyword:{kw}"

    return False, "auto:fast_lookup"


def split_thinking(text: str) -> tuple[str, str | None]:
    """Separate Qwen3 <think>...</think> reasoning blocks from the final user reply."""
    thoughts = [m.strip() for m in THINK_PATTERN.findall(text) if m.strip()]
    cleaned = THINK_PATTERN.sub("", text).strip()
    return cleaned, ("\n\n".join(thoughts) if thoughts else None)


def parse_tool_payload(content: Any) -> Any:
    """Best-effort parse of MCP tool output (handles JSON strings or MCP content blocks)."""
    if isinstance(content, list) and content and isinstance(content[0], dict) and "text" in content[0]:
        content = content[0]["text"]
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def extract_turn_tools(turn_messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Pair AI tool_calls with their corresponding ToolMessage outputs for the current turn."""
    outputs_by_id: dict[str, Any] = {}
    for msg in turn_messages:
        if isinstance(msg, ToolMessage):
            outputs_by_id[msg.tool_call_id] = parse_tool_payload(msg.content)

    tools_used: list[dict[str, Any]] = []
    for msg in turn_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tools_used.append({
                    "tool": tc["name"],
                    "args": tc.get("args", {}),
                    "output": outputs_by_id.get(tc.get("id", "")),
                })
    return tools_used


class RintisOrchestrator:
    """Manages MCP tool discovery and in-process async LangGraph execution."""

    def __init__(self) -> None:
        self.mcp_client: MultiServerMCPClient | None = None
        self.tools: list[Any] = []
        self._agents: dict[str, Any] = {}

    async def initialize(self) -> None:
        """Connect to the Rintis MCP server and load its tool schemas."""
        self.mcp_client = MultiServerMCPClient(
            {
                "rintis-graph": {
                    "transport": "streamable_http",
                    "url": MCP_SERVER_URL,
                }
            }
        )
        self.tools = await self.mcp_client.get_tools()
        self._agents.clear()

    async def ensure_ready(self) -> None:
        """Lazy-initialize MCP tools if not already loaded."""
        if not self.tools:
            await self.initialize()

    def _get_agent(self, model_name: str, use_thinking: bool) -> Any:
        """Build or return a cached stateless LangGraph ReAct agent (history comes from Redis/Postgres)."""
        if not GATEWAY_API_KEY or GATEWAY_API_KEY == "your-gateway-api-key-here":
            raise RuntimeError(
                "GATEWAY_API_KEY is not configured. Set it in your environment or .env file."
            )

        effort = "medium" if use_thinking else "none"
        cache_key = f"{model_name}::{effort}"
        if cache_key not in self._agents:
            llm = ChatOpenAI(
                model=model_name,
                api_key=GATEWAY_API_KEY,
                base_url=GATEWAY_BASE_URL,
                temperature=AGENT_TEMPERATURE,
                reasoning_effort=effort,
            )
            self._agents[cache_key] = create_react_agent(
                model=llm,
                tools=self.tools,
                prompt=SYSTEM_PROMPT,
            )
        return self._agents[cache_key]

    def _build_input_messages(
        self,
        message: str,
        lab_filter: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> list[BaseMessage]:
        """Construct LangChain messages from Redis/Postgres history and current user message."""
        msgs: list[BaseMessage] = []
        if history:
            for turn in history:
                role = turn.get("role", "user").lower()
                content = turn.get("content", "")
                if not content:
                    continue
                if role == "assistant":
                    msgs.append(AIMessage(content=content))
                else:
                    msgs.append(HumanMessage(content=content))

        user_text = f"[Preferred Lab Filter: {lab_filter}]\n{message}" if lab_filter else message
        msgs.append(HumanMessage(content=user_text))
        return msgs

    async def chat(
        self,
        message: str,
        lab_filter: str | None = None,
        history: list[dict[str, str]] | None = None,
        model: str | None = None,
        include_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Run a full async agent turn in-process."""
        await self.ensure_ready()
        model_name = model or GATEWAY_MODEL
        use_thinking, thinking_reason = should_enable_thinking(message, override=include_thinking)
        agent = self._get_agent(model_name, use_thinking=use_thinking)

        input_messages = self._build_input_messages(message, lab_filter=lab_filter, history=history)
        result = await agent.ainvoke(
            {"messages": input_messages},
            config={"recursion_limit": AGENT_RECURSION_LIMIT},
        )

        turn_messages: list[BaseMessage] = result["messages"][len(input_messages) - 1 :]
        tools_used = extract_turn_tools(turn_messages)

        raw_reply = ""
        for msg in reversed(turn_messages):
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                raw_reply = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        reply, thinking = split_thinking(raw_reply)
        return {
            "reply": reply,
            "thinking": thinking if include_thinking else None,
            "thinking_used": use_thinking,
            "thinking_reason": thinking_reason,
            "tools_used": tools_used,
            "model": model_name,
        }

    async def stream_chat(
        self,
        message: str,
        lab_filter: str | None = None,
        history: list[dict[str, str]] | None = None,
        model: str | None = None,
        include_thinking: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE events (tool_start, tool_end, token, done) in-process."""
        await self.ensure_ready()
        model_name = model or GATEWAY_MODEL
        use_thinking, thinking_reason = should_enable_thinking(message, override=include_thinking)
        agent = self._get_agent(model_name, use_thinking=use_thinking)

        input_messages = self._build_input_messages(message, lab_filter=lab_filter, history=history)
        collected_chunks: list[str] = []
        tools_used: list[dict[str, Any]] = []

        async for event in agent.astream_events(
            {"messages": input_messages},
            config={"recursion_limit": AGENT_RECURSION_LIMIT},
            version="v2",
        ):
            kind = event.get("event")
            if kind == "on_tool_start":
                yield {
                    "event": "tool_start",
                    "data": {"tool": event.get("name"), "input": event.get("data", {}).get("input")},
                }
            elif kind == "on_tool_end":
                output = parse_tool_payload(event.get("data", {}).get("output"))
                tools_used.append({"tool": event.get("name"), "output": output})
                yield {
                    "event": "tool_end",
                    "data": {"tool": event.get("name"), "output": output},
                }
            elif kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and getattr(chunk, "content", None) and not getattr(chunk, "tool_call_chunks", None):
                    text = chunk.content if isinstance(chunk.content, str) else ""
                    if text:
                        collected_chunks.append(text)
                        yield {"event": "token", "data": {"text": text}}

        full_text = "".join(collected_chunks)
        reply, thinking = split_thinking(full_text)
        yield {
            "event": "done",
            "data": {
                "reply": reply,
                "thinking": thinking if include_thinking else None,
                "thinking_used": use_thinking,
                "thinking_reason": thinking_reason,
                "tools_used": tools_used,
                "model": model_name,
            },
        }


orchestrator = RintisOrchestrator()
