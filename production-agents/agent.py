# agent.py
import ast
import os
import uuid
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from rapidfuzz import fuzz
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langchain_experimental.utilities import PythonREPL
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph.store.base import BaseStore
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.config import get_stream_writer
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langchain_groq import ChatGroq

# ----------------------------------------------------------------------
# Load env vars
# ----------------------------------------------------------------------
load_dotenv()

# ----------------------------------------------------------------------
# LLM definition (keep exactly the same)
# ----------------------------------------------------------------------
groq_model_name = "openai/gpt-oss-120b"
llm = ChatGroq(model=groq_model_name)

# ----------------------------------------------------------------------
# Enhanced state (adds a few counters)
# ----------------------------------------------------------------------
class State(MessagesState):
    summary: str = ""
    tool_calls_count: int = 0
    word_count: int = 0


def is_near_duplicate(a: str, b: str, threshold: int = 90) -> bool:
    """True if two strings are ≥ `threshold` similar."""
    return fuzz.token_set_ratio(a, b) >= threshold


DB_URI = os.getenv("DATABASE_URL")


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------
serper = GoogleSerperAPIWrapper()
python_repl = PythonREPL()
duck_duck_go_search_tool = DuckDuckGoSearchRun()
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
tavily_search_web_tool = TavilySearch(max_results=5)


@tool("wikipedia")
def wikipedia_tool(query: str) -> str:
    """Perform a Wikipedia search and return a summary of the article."""
    writer = get_stream_writer()
    writer({"data": f"Performing Wikipedia search for: {query}"})
    return wikipedia.run(query)


@tool("python")
def python_repl_tool(code: str) -> str:
    """Execute Python code in a persistent Python REPL."""
    writer = get_stream_writer()
    writer({"data": "Executing Python code"})
    return python_repl.run(code)


@tool
def google_serper_search(query: str) -> str:
    """Perform a Google-quality web search using Serper.dev."""
    writer = get_stream_writer()
    writer({"data": f"Performing Google search for: {query}"})
    return serper.run(query)


tools = [
    tavily_search_web_tool,
    # google_serper_search,
    wikipedia_tool,
    # python_repl_tool,
]
tools_by_name = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

MAX_TOOL_CALLS = 12
MAX_WORD_COUNT = 30_000

# ----------------------------------------------------------------------
# System prompt (unchanged)
# ----------------------------------------------------------------------
tool_descriptions = [
    f"Tool: {t.name} → {getattr(t, 'description', 'No description')}" for t in tools
]
dynamic_tools_text = "\n".join(tool_descriptions)

SYSTEM_PROMPT = f"""You are a tool-using assistant with memory capabilities who gives brief and concise answers.

Available tools:
{dynamic_tools_text}

You must respond in ONE of these ways:
1. Call tool(s) using valid tool calls
2. Provide a final answer directly to the user

Rules:
- Use tools when external information is needed
- Provide comprehensive and accurate answers, but again be as brief as possible.
- Remember user preferences and context from previous interactions
""".strip()


# ----------------------------------------------------------------------
# Helper utilities (unchanged)
# ----------------------------------------------------------------------
def get_allowed_args(tool):
    """Extract valid argument names from a LangChain tool schema."""
    if hasattr(tool, "args_schema") and tool.args_schema:
        return set(tool.args_schema.model_fields.keys())
    if hasattr(tool, "input_schema"):
        return set(tool.input_schema.model_fields.keys())
    return set()


def count_words_in_messages(messages):
    """Count total words in a list of LangChain messages."""
    total = 0
    for m in messages:
        if hasattr(m, "content") and isinstance(m.content, str):
            total += len(m.content.split())
    return total


async def inject_long_term_memory(state: State, config, *, store: BaseStore):
    """Inject long‑term memories at the start of each conversation."""
    user_id = config["configurable"]["user_id"]
    namespace = ("memories", user_id)

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    query_context = user_messages[-1].content if user_messages else ""

    memories = await store.asearch(namespace, query=query_context, limit=10)

    if memories:
        memory_facts = []
        for mem in memories:
            fact = mem.value.get("fact", "")
            ts = mem.value.get("timestamp", "")
            if fact:
                memory_facts.append(f"- {fact} (recorded: {ts})")

        if memory_facts:
            memory_text = "\n".join(memory_facts)
            mem_msg = SystemMessage(
                content=f"Known facts about the user:\n{memory_text}\n\nUse this information to personalize your responses."
            )
            msgs = state["messages"]
            if msgs and isinstance(msgs[0], SystemMessage):
                return {"messages": [msgs[0], mem_msg] + msgs[1:]}
            return {"messages": [mem_msg] + msgs}
    return state


async def summarize_conversation(state: State, config):
    """Summarize when the conversation grows beyond the word limit."""
    messages = state["messages"]
    word_count = count_words_in_messages(messages)

    if word_count < MAX_WORD_COUNT:
        return state

    writer = get_stream_writer()
    writer({"data": f"📝 Summarizing conversation ({word_count} words)..."})

    recent = 10
    keep = messages[-recent:]
    to_summarize = messages[:-recent]

    if not to_summarize:
        return state

    convo_text = "\n".join(
        f"{msg.__class__.__name__}: {msg.content}"
        for msg in to_summarize
        if hasattr(msg, "content")
    )

    prompt = f"""Summarize the following conversation concisely, preserving:
1. Key facts and decisions made
2. User preferences mentioned
3. Important context for future interactions

Conversation:
{convo_text}

Provide a clear, structured summary in 1‑3 paragraphs."""
    summary_resp = await llm.ainvoke([HumanMessage(content=prompt)])
    summary = summary_resp.content

    summary_msg = SystemMessage(content=f"Previous conversation summary:\n{summary}")
    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    new_messages = system_msgs + [summary_msg] + keep

    writer({"data": "✓ Conversation summarized"})
    return {
        "messages": new_messages,
        "summary": summary,
        "word_count": count_words_in_messages(new_messages),
    }


async def manage_memory(state: State, config, *, store: BaseStore):
    """Extract facts from recent turns and upsert them into the vector store."""
    user_id = config["configurable"]["user_id"]
    namespace = ("memories", user_id)

    recent = state["messages"][-6:]
    convo_text = "\n".join(
        f"{msg.__class__.__name__}: {msg.content}"
        for msg in recent
        if hasattr(msg, "content") and msg.content
    )

    extraction_prompt = f"""Analyze this conversation and extract factual information about the user that should be remembered for future interactions.

Focus on:
- User preferences (likes, dislikes, interests)
- Personal information (name, location, occupation, etc.)
- Goals or objectives mentioned
- Specific requests or requirements
- Important decisions or conclusions

Conversation:
{convo_text}

Return ONLY a JSON list of facts. Each fact should be a concise, standalone statement.
Format: ["fact 1", "fact 2", "fact 3"]

If there are no memorable facts, return an empty list: []"""
    try:
        resp = await llm.ainvoke([HumanMessage(content=extraction_prompt)])
        facts_text = resp.content.strip()
        facts = ast.literal_eval(facts_text) if facts_text.startswith("[") else []

        if not facts:
            return state

        writer = get_stream_writer()
        writer({"data": f"💾 Processing {len(facts)} new memory facts..."})

        for fact in facts:
            if not fact or not isinstance(fact, str):
                continue

            similar = await store.asearch(namespace, query=fact, limit=12)
            already = False
            for mem in similar:
                existing = mem.value.get("fact", "")
                if existing and is_near_duplicate(fact, existing):
                    await store.aput(
                        namespace,
                        mem.key,
                        {
                            **mem.value,
                            "fact": fact,
                            "timestamp": datetime.now().isoformat(),
                            "updated": True,
                        },
                    )
                    writer({"data": f"✓ Updated memory: {fact[:50]}..."})
                    already = True
                    break

            if not already:
                key = f"memory_{uuid.uuid4().hex[:8]}"
                await store.aput(
                    namespace,
                    key,
                    {"fact": fact, "timestamp": datetime.now().isoformat(), "created": True},
                )
                writer({"data": f"✓ Saved new memory: {fact[:50]}..."})
    except Exception as e:
        print(f"[ERROR] Memory extraction failed: {e}")

    return state


# ----------------------------------------------------------------------
# Agent graph nodes (unchanged)
# ----------------------------------------------------------------------
def tool_guard(state: State):
    """Repair tool calls that miss required arguments."""
    last_msg = state["messages"][-1]

    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return state

    for call in last_msg.tool_calls:
        tool_name = call["name"]
        args = dict(call.get("args", {}))

        tool_obj = tools_by_name.get(tool_name)
        if not tool_obj:
            continue

        allowed = get_allowed_args(tool_obj)
        cleaned = {k: v for k, v in args.items() if k in allowed}

        # If a required "query" argument is missing, fall back to the latest human message
        if "query" in allowed and not cleaned.get("query"):
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    cleaned["query"] = msg.content
                    break

        if cleaned != args:
            print(f"[TOOL REPAIRED] {tool_name}\n  before: {args}\n  after: {cleaned}")

        call["args"] = cleaned
    return state


async def llm_call(state: State):
    """Invoke the LLM (inject system prompt if missing)."""
    msgs = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in msgs):
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + msgs
    ai_msg = await llm_with_tools.ainvoke(msgs)
    return {"messages": [ai_msg]}


async def tool_node(state: State):
    """Run each tool call and collect observations."""
    observations = []
    last_msg = state["messages"][-1]
    count = state.get("tool_calls_count", 0)

    for call in last_msg.tool_calls:
        tool_obj = tools_by_name[call["name"]]
        obs = await tool_obj.ainvoke(call["args"])
        observations.append(ToolMessage(content=obs, tool_call_id=call["id"]))
        count += 1

    return {"messages": observations, "tool_calls_count": count}


# ----------------------------------------------------------------------
# Conditional routing logic (unchanged)
# ----------------------------------------------------------------------
def should_continue(state: State) -> Literal["tool_guard", "summarize_conversation", "manage_memory"]:
    """Decide the next node after an LLM turn."""
    last_msg = state["messages"][-1]

    # Too many tool calls → go straight to memory management (or summarise first)
    if state.get("tool_calls_count", 0) >= MAX_TOOL_CALLS:
        if count_words_in_messages(state["messages"]) >= MAX_WORD_COUNT:
            return "summarize_conversation"
        return "manage_memory"

    # If the LLM emitted tool calls, we need to guard & execute them
    if last_msg.tool_calls:
        return "tool_guard"

    # Otherwise check if we need to summarise before final memory step
    if count_words_in_messages(state["messages"]) >= MAX_WORD_COUNT:
        return "summarize_conversation"

    return "manage_memory"


# ----------------------------------------------------------------------
# Build the graph (once, at startup)

def build_agent_graph() -> StateGraph:
    """
    Build the *raw* StateGraph (un‑compiled).  The caller will compile it
    with a checkpoint, a store and a per‑request config.
    """
    graph = StateGraph(State)

    # ---- nodes ------------------------------------------------
    graph.add_node("inject_memory", inject_long_term_memory)
    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_guard", tool_guard)
    graph.add_node("tool_node", tool_node)
    graph.add_node("summarize_conversation", summarize_conversation)
    graph.add_node("manage_memory", manage_memory)

    # ---- fixed edges -----------------------------------------
    graph.add_edge(START, "inject_memory")
    graph.add_edge("inject_memory", "llm_call")

    # ---- conditional routing ---------------------------------
    graph.add_conditional_edges(
        "llm_call",
        should_continue,
        {
            "tool_guard": "tool_guard",
            "summarize_conversation": "summarize_conversation",
            "manage_memory": "manage_memory",
        },
    )

    # ---- remaining edges -------------------------------------
    graph.add_edge("tool_guard", "tool_node")
    graph.add_edge("tool_node", "llm_call")
    graph.add_edge("summarize_conversation", "manage_memory")
    graph.add_edge("manage_memory", END)

    # **Do NOT compile here** – the caller will do it with the right
    # checkpoint / store / config.
    return graph          # <-- raw StateGraph, not compiled