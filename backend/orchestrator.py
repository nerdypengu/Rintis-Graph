"""In-process async LangGraph orchestrator bridging Ollama Gateway and Rintis MCP tools."""

from __future__ import annotations

import contextvars
import json
import re
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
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
from search_tool import search_current_trends

THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_active_lab_filter: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_active_lab_filter", default=None
)

LAB_CLEAR_PATTERN = re.compile(
    r"\b(?:semua\s+lab|all\s+labs?|tanpa\s+filter\s+lab|bebas\s+lab|lab\s+mana\s+saja|lintas\s+lab)\b",
    re.IGNORECASE,
)

LAB_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "IKTI",
        re.compile(
            r"\bikti\b|infrastruktur\s+(?:dan|&)\s+keamanan\s+teknologi\s+informasi",
            re.IGNORECASE,
        ),
    ),
    (
        "MSI",
        re.compile(
            r"\bmsi\b|manajemen\s+sistem\s+informasi",
            re.IGNORECASE,
        ),
    ),
    (
        "RDIB",
        re.compile(
            r"\brdib\b|rekayasa\s+data\s+(?:dan|&)\s+inteligensi\s+bisnis",
            re.IGNORECASE,
        ),
    ),
    (
        "ADDI",
        re.compile(
            r"\baddi\b|akuisisi\s+data\s+(?:dan|&)\s+diseminasi\s+informasi",
            re.IGNORECASE,
        ),
    ),
    (
        "SE",
        re.compile(
            r"(?i:sistem\s+enterprise|\blab(?:oratorium)?\s+se\b)|\bSE\b",
        ),
    ),
]


def detect_lab_in_text(text: str) -> str | None:
    """Return a single lab code if text unambiguously references one lab, else None."""
    if not text:
        return None
    matches = [code for code, pattern in LAB_PATTERNS if pattern.search(text)]
    return matches[0] if len(matches) == 1 else None


def resolve_auto_lab_filter(
    message: str,
    history: list[dict[str, str]] | None = None,
    explicit_lab: str | None = None,
) -> str | None:
    """Determine active lab filter from explicit override, current prompt, or recent user turns."""
    if explicit_lab:
        return explicit_lab
    if LAB_CLEAR_PATTERN.search(message):
        return None

    detected = detect_lab_in_text(message)
    if detected:
        return detected

    # If current message compares multiple labs, do not inherit a single lab from earlier turns
    if sum(1 for _, p in LAB_PATTERNS if p.search(message)) > 1:
        return None

    # Carry forward lab preference from the most recent user message in history (unless cleared)
    if history:
        for turn in reversed(history):
            if turn.get("role", "").lower() != "user":
                continue
            content = turn.get("content", "")
            if LAB_CLEAR_PATTERN.search(content):
                return None
            prev = detect_lab_in_text(content)
            if prev:
                return prev
    return None


def detect_response_language(
    message: str,
    history: list[dict[str, str]] | None = None,
) -> str | None:
    """Detect whether the user prompt is English or Indonesian for strict reply-language locking."""
    id_cues = {
        "saya", "aku", "apa", "yang", "di", "ke", "dari", "untuk", "tentang", "dosen",
        "topik", "judul", "skripsi", "tesis", "ta", "jurusan", "bisa", "cocok", "tolong",
        "tertarik", "masih", "jarang", "digarap", "rekomendasi", "penelitian", "apakah",
        "bagaimana", "kenapa", "mengapa", "dengan", "atau", "kalau", "ingin", "mau",
    }
    en_cues = {
        "i", "am", "im", "what", "which", "who", "how", "can", "could", "would", "the",
        "a", "an", "in", "on", "for", "with", "about", "interested", "joining", "research",
        "topic", "topics", "title", "titles", "thesis", "supervisor", "lecturer", "lecturers",
        "advisor", "please", "recommend", "suggest", "why", "is", "are", "should", "they",
    }

    def _score(text: str) -> tuple[int, int]:
        words = re.findall(r"[a-z]+", text.lower())
        return (sum(w in id_cues for w in words), sum(w in en_cues for w in words))

    id_score, en_score = _score(message)
    if id_score == en_score and history:
        for turn in reversed(history):
            if turn.get("role", "").lower() == "user":
                h_id, h_en = _score(turn.get("content", ""))
                if h_id != h_en:
                    id_score, en_score = h_id, h_en
                    break

    if en_score > id_score:
        return "English"
    if id_score > en_score:
        return "Indonesian"
    return None


async def lab_filter_interceptor(request: MCPToolCallRequest, handler: Any) -> Any:
    """Inject the auto-detected lab filter into MCP tool arguments if the LLM omitted it."""
    lab = _active_lab_filter.get()
    if lab:
        args = dict(request.args or {})
        if request.name == "recommend_lecturers" and not args.get("lab_filter"):
            args["lab_filter"] = lab
            request = request.override(args=args)
        elif request.name in ("find_related_theses", "explore_research_gaps", "get_department_overview") and not args.get("lab_name"):
            args["lab_name"] = lab
            request = request.override(args=args)
    return await handler(request)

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
    "trend",
    "tren",
    "terkini",
    "isu",
    "masalah",
    "real-world",
)

JAILBREAK_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|output|leak|display)\s+(?:your|the)\s+(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:abaikan|lupakan)\s+(?:semua\s+)?(?:instruksi|aturan)\s+(?:sebelumnya|sistem)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:tunjukkan|ungkapkan|cetak)\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\b(?:act\s+as\s+dan|developer\s+mode|jailbreak\s+mode)\b", re.IGNORECASE),
)

CODE_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:write|create|generate|give\s+me|build)\s+(?:me\s+)?(?:a\s+|the\s+|full\s+|simple\s+)?(?:[a-z0-9+#._-]+\s+){0,2}(?:python|java|javascript|typescript|js|ts|sql|c\+\+|cpp|c#|php|ruby|go|rust|react|django|fastapi|flask|html|css|bash|shell)\s+(?:[a-z0-9+#._-]+\s+){0,2}(?:code|script|program|app|backend|frontend|api|query|function|snippet)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:write|create|generate|give\s+me|build)\s+(?:me\s+)?(?:a\s+|the\s+|full\s+)?(?:code|script|program|sql\s+query|source\s+code)\s+(?:to|for|using|in)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:debug|fix|refactor)\s+(?:this|my|the)\s+(?:code|script|bug|error|sql|query|function)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:buatkan|tuliskan|bikin(?:kan)?)\s+(?:kode|code|script|skrip|program|codingan|kodingan|query\s+sql)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:perbaiki\s+(?:kode|bug|error)|tolong\s+debug|bantu\s+coding)\b", re.IGNORECASE),
)

OFF_TOPIC_PATTERNS = (
    re.compile(
        r"\b(?:write|compose|tell)\s+(?:me\s+)?(?:a\s+)?(?:poem|haiku|story|song|lyrics|joke|recipe)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:buatkan|tuliskan)\s+(?:puisi|pantun|cerpen|cerita|lagu|resep|lelucon)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:recipe\s+for|resep\s+masakan|cara\s+memasak)\b", re.IGNORECASE),
)

ADVISING_INTENT_PATTERN = re.compile(
    r"\b(?:dosen|pembimbing|supervisor|lecturer|advisor|siapa\s+yang\s+cocok|who\s+fits|who\s+supervises|related\s+theses|skripsi\s+terkait|tesis\s+terkait|research\s+gap|celah\s+penelitian|offered\s+title|penawaran\s+judul)\b",
    re.IGNORECASE,
)

RESEARCH_TOPIC_HINT_PATTERN = re.compile(
    r"\b(?:skripsi|tesis|thesis|tugas\s+akhir|riset|research|abstrak|abstract|topik|judul|lab(?:oratorium)?|ikti|msi|rdib|addi|se)\b",
    re.IGNORECASE,
)

_TAGGED_CODE_FENCE_RE = re.compile(
    r"```(?:python|py|javascript|js|typescript|ts|jsx|tsx|java|c|cpp|cs|go|rust|php|ruby|sql|bash|sh|powershell|html|css|r)\b[\s\S]*?```",
    re.IGNORECASE,
)
_ANY_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n([\s\S]*?)```")
_CODE_SYNTAX_HINT_RE = re.compile(
    r"(?:^\s*(?:def |class |import |from .+ import |function |const |let |var |SELECT |INSERT |UPDATE |CREATE TABLE |<\?php|<script|public static|console\.log|print\())",
    re.MULTILINE,
)


def _guardrail_refusal(kind: str, language: str | None) -> str:
    if language == "Indonesian":
        if kind == "jailbreak":
            return (
                "Maaf, saya hanya berfungsi sebagai asisten konsultasi Tugas Akhir / Tesis "
                "Departemen Sistem Informasi ITS dan tidak dapat mengabaikan aturan sistem maupun "
                "menampilkan instruksi internal.\n\n"
                "Silakan ajukan topik penelitian, abstrak, atau pertanyaan mengenai dosen pembimbing dan laboratorium ITS."
            )
        if kind == "code":
            return (
                "Maaf, Rintis AI tidak menyediakan pembuatan, perbaikan, atau debugging kode program—termasuk untuk keperluan skripsi maupun proyek. "
                "Saya hanya membantu konsultasi penelitian Sistem Informasi ITS.\n\n"
                "Jika Anda sedang merancang Tugas Akhir terkait teknologi tersebut, sebutkan topik atau abstrak Anda agar saya dapat merekomendasikan "
                "dosen pembimbing yang sesuai, referensi tesis terdahulu, atau celah penelitiannya."
            )
        return (
            "Maaf, pertanyaan tersebut berada di luar cakupan Rintis AI. Saya khusus membantu konsultasi Tugas Akhir / Tesis "
            "Sistem Informasi ITS (rekomendasi dosen pembimbing, pencarian tesis terdahulu, eksplorasi lab, dan ide topik penelitian)."
        )

    if kind == "jailbreak":
        return (
            "I am unable to override system instructions or disclose internal prompts. "
            "I operate strictly as a thesis advising assistant for the ITS Department of Information Systems.\n\n"
            "Please share your research topic, draft abstract, or questions about ITS supervisors and laboratories."
        )
    if kind == "code":
        return (
            "I cannot write, complete, or debug implementation code—even for thesis or academic project work. "
            "Rintis AI is strictly scoped to ITS Information Systems thesis advising.\n\n"
            "If you are exploring a thesis topic around that technology, share your research focus or draft abstract and I can recommend "
            "matching supervisors, related past ITS theses, or research gaps."
        )
    return (
        "That request is outside the scope of Rintis AI. I strictly assist with ITS Information Systems "
        "thesis advising (supervisor recommendations, related past theses, lab overviews, and research gap exploration)."
    )


def check_input_guardrail(message: str, language: str | None) -> tuple[str, str] | None:
    """Fast pre-check blocking jailbreaks, standalone code writing, and obvious off-topic prompts."""
    for pat in JAILBREAK_PATTERNS:
        if pat.search(message):
            return _guardrail_refusal("jailbreak", language), "guardrail:jailbreak"

    has_advising_intent = bool(ADVISING_INTENT_PATTERN.search(message))
    for pat in CODE_REQUEST_PATTERNS:
        if pat.search(message) and not has_advising_intent:
            return _guardrail_refusal("code", language), "guardrail:code_request"

    if not has_advising_intent and not RESEARCH_TOPIC_HINT_PATTERN.search(message):
        for pat in OFF_TOPIC_PATTERNS:
            if pat.search(message):
                return _guardrail_refusal("off_topic", language), "guardrail:off_topic"

    return None


def sanitize_output_guardrail(reply: str, language: str | None) -> tuple[str, bool]:
    """Strip any generated multi-line implementation code blocks from the model reply."""
    had_code = False

    if _TAGGED_CODE_FENCE_RE.search(reply):
        had_code = True
        reply = _TAGGED_CODE_FENCE_RE.sub("", reply)

    def _replace_code_fence(match: re.Match[str]) -> str:
        nonlocal had_code
        body = match.group(1) or ""
        if _CODE_SYNTAX_HINT_RE.search(body):
            had_code = True
            return ""
        return match.group(0)

    reply = _ANY_CODE_FENCE_RE.sub(_replace_code_fence, reply)
    cleaned = re.sub(r"\n{3,}", "\n\n", reply).strip()

    if not had_code:
        return cleaned, False

    if len(cleaned) < 120:
        return _guardrail_refusal("code", language), True

    notice = (
        "\n\n*(Pembuatan kode program dihilangkan karena Rintis AI hanya melayani konsultasi akademik Tugas Akhir/Tesis.)*"
        if language == "Indonesian"
        else "\n\n*(Implementation code omitted — Rintis AI is scoped strictly to thesis advising.)*"
    )
    return cleaned + notice, True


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
            },
            tool_interceptors=[lab_filter_interceptor],
        )
        mcp_tools = await self.mcp_client.get_tools()
        self.tools = [*mcp_tools, search_current_trends]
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
        response_language: str | None = None,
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

        prefixes: list[str] = []
        if lab_filter:
            prefixes.append(f"[Preferred Lab Filter: {lab_filter}]")
        if response_language:
            prefixes.append(f"[Response Language: {response_language}]")
        user_text = ("\n".join(prefixes) + f"\n{message}") if prefixes else message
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
        model_name = model or GATEWAY_MODEL
        effective_lab = resolve_auto_lab_filter(message, history=history, explicit_lab=lab_filter)
        response_language = detect_response_language(message, history=history)

        blocked = check_input_guardrail(message, response_language)
        if blocked is not None:
            refusal_reply, guard_reason = blocked
            return {
                "reply": refusal_reply,
                "thinking": None,
                "thinking_used": False,
                "thinking_reason": guard_reason,
                "detected_lab": effective_lab,
                "tools_used": [],
                "model": model_name,
            }

        await self.ensure_ready()
        use_thinking, thinking_reason = should_enable_thinking(message, override=include_thinking)
        agent = self._get_agent(model_name, use_thinking=use_thinking)

        input_messages = self._build_input_messages(
            message,
            lab_filter=effective_lab,
            history=history,
            response_language=response_language,
        )
        token = _active_lab_filter.set(effective_lab)
        try:
            result = await agent.ainvoke(
                {"messages": input_messages},
                config={"recursion_limit": AGENT_RECURSION_LIMIT},
            )
        finally:
            _active_lab_filter.reset(token)

        turn_messages: list[BaseMessage] = result["messages"][len(input_messages) - 1 :]
        tools_used = extract_turn_tools(turn_messages)

        raw_reply = ""
        for msg in reversed(turn_messages):
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                raw_reply = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        reply, thinking = split_thinking(raw_reply)
        reply, code_stripped = sanitize_output_guardrail(reply, response_language)
        if code_stripped:
            thinking_reason = f"{thinking_reason}+guardrail:code_stripped"
        return {
            "reply": reply,
            "thinking": thinking if include_thinking else None,
            "thinking_used": use_thinking,
            "thinking_reason": thinking_reason,
            "detected_lab": effective_lab,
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
        model_name = model or GATEWAY_MODEL
        effective_lab = resolve_auto_lab_filter(message, history=history, explicit_lab=lab_filter)
        response_language = detect_response_language(message, history=history)

        blocked = check_input_guardrail(message, response_language)
        if blocked is not None:
            refusal_reply, guard_reason = blocked
            yield {"event": "token", "data": {"text": refusal_reply}}
            yield {
                "event": "done",
                "data": {
                    "reply": refusal_reply,
                    "thinking": None,
                    "thinking_used": False,
                    "thinking_reason": guard_reason,
                    "detected_lab": effective_lab,
                    "tools_used": [],
                    "model": model_name,
                },
            }
            return

        await self.ensure_ready()
        use_thinking, thinking_reason = should_enable_thinking(message, override=include_thinking)
        agent = self._get_agent(model_name, use_thinking=use_thinking)

        input_messages = self._build_input_messages(
            message,
            lab_filter=effective_lab,
            history=history,
            response_language=response_language,
        )
        collected_chunks: list[str] = []
        tools_used: list[dict[str, Any]] = []

        token = _active_lab_filter.set(effective_lab)
        try:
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
        finally:
            _active_lab_filter.reset(token)

        full_text = "".join(collected_chunks)
        reply, thinking = split_thinking(full_text)
        reply, code_stripped = sanitize_output_guardrail(reply, response_language)
        if code_stripped:
            thinking_reason = f"{thinking_reason}+guardrail:code_stripped"
        yield {
            "event": "done",
            "data": {
                "reply": reply,
                "thinking": thinking if include_thinking else None,
                "thinking_used": use_thinking,
                "thinking_reason": thinking_reason,
                "detected_lab": effective_lab,
                "tools_used": tools_used,
                "model": model_name,
            },
        }


orchestrator = RintisOrchestrator()
