# app.py — Production-ready LangGraph + FastAPI
# Async Postgres persistence, streaming, tools, and self-validation

from typing import TypedDict, Annotated, List
from contextlib import asynccontextmanager
import os
import json

from dotenv import load_dotenv
from fastapi import FastAPI, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from langgraph.graph import StateGraph, END, add_messages
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from langchain_groq import ChatGroq
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_tavily import TavilySearch

# -------------------------------------------------------------------
# ENV
# -------------------------------------------------------------------

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

# -------------------------------------------------------------------
# STATE
# -------------------------------------------------------------------

class State(TypedDict):
    messages: Annotated[List, add_messages]
    validation: dict

# -------------------------------------------------------------------
# LLMs
# -------------------------------------------------------------------

agent_llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
validator_llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

# -------------------------------------------------------------------
# TOOLS
# -------------------------------------------------------------------

search_tool = TavilySearch(max_results=5)
agent_llm_with_tools = agent_llm.bind_tools([search_tool])

# -------------------------------------------------------------------
# GRAPH NODES
# -------------------------------------------------------------------

async def agent_node(state: State):
    """Main reasoning step"""
    response = await agent_llm_with_tools.ainvoke(state["messages"])
    return {"messages": [response]}


async def tool_node(state: State):
    """Process tool calls safely"""
    last = state["messages"][-1]
    tool_messages = []

    for call in getattr(last, "tool_calls", []):
        if call["name"] == "tavily_search_results_json":
            args = call["args"]
            # Fix type for include_images
            if "include_images" in args:
                if isinstance(args["include_images"], str):
                    args["include_images"] = args["include_images"].lower() == "true"
            result = await search_tool.ainvoke(args)
            tool_messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
    return {"messages": tool_messages}


def tool_router(state: State):
    """Route to tool if tool calls exist"""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "validator"


async def validator_node(state: State):
    """Validate the last agent answer"""
    user_msg = next(m.content for m in state["messages"] if isinstance(m, HumanMessage))
    answer = state["messages"][-1].content

    prompt = f"""
You are a strict answer validator.

User question:
{user_msg}

Model answer:
{answer}

Return JSON ONLY:
{{
  "valid": true | false,
  "feedback": "Explain what is missing or incorrect if invalid"
}}
"""
    result = await validator_llm.ainvoke([SystemMessage(content=prompt)])
    try:
        validation = json.loads(result.content)
    except Exception:
        validation = {"valid": False, "feedback": "Validator returned invalid JSON."}

    return {"validation": validation}


def retry_router(state: State):
    """Route based on validation"""
    return END if state["validation"]["valid"] else "retry"


async def retry_node(state: State):
    """Inject feedback for retry"""
    feedback = state["validation"]["feedback"]
    return {
        "messages": [
            SystemMessage(
                content=(
                    "Your previous answer was invalid.\n"
                    f"Feedback: {feedback}\n"
                    "Please fix your answer."
                )
            )
        ],
        "__next__": "agent",
    }

# -------------------------------------------------------------------
# BUILD GRAPH
# -------------------------------------------------------------------

workflow = StateGraph(State)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_node("validator", validator_node)
workflow.add_node("retry", retry_node)

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", tool_router)
workflow.add_edge("tools", "agent")
workflow.add_conditional_edges("validator", retry_router)
workflow.add_edge("retry", "agent")

# -------------------------------------------------------------------
# FASTAPI + ASYNC CHECKPOINTER
# -------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as checkpointer:
        await checkpointer.setup()
        app.state.graph = workflow.compile(checkpointer=checkpointer)
        yield

app = FastAPI(title="LangGraph Agentic API", lifespan=lifespan)

# -------------------------------------------------------------------
# CORS
# -------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------
# STREAMING
# -------------------------------------------------------------------
async def generate_stream(graph, thread_id: str, message: str):
    config = {"configurable": {"thread_id": thread_id}}
    yield f'data: {{"type":"start","thread_id":"{thread_id}"}}\n\n'

    async for state in graph.astream({"messages": [HumanMessage(content=message)]}, config=config):
        messages = state.get("messages", [])
        if not messages:
            continue  # skip this tick if no messages yet
        last = messages[-1]
        if hasattr(last, "content") and isinstance(last.content, str):
            yield f'data: {{"type":"message","content":{json.dumps(last.content)}}}\n\n'

    yield 'data: {"type":"end"}\n\n'

# -------------------------------------------------------------------
# ROUTES
# -------------------------------------------------------------------

@app.post("/chat/{thread_id}")
async def chat_stream(thread_id: str = Path(...), message: str = Query(...)):
    return StreamingResponse(
        generate_stream(app.state.graph, thread_id, message),
        media_type="text/event-stream",
    )


@app.get("/chat/{thread_id}/history")
async def history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = app.state.graph.get_state(config)
    messages = state.values.get("messages", [])
    return {"thread_id": thread_id, "messages": [m.dict() for m in messages[-10:]]}

# -------------------------------------------------------------------
# RUN
# -------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
