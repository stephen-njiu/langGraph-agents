# --------------------------------------------------------------
# main.py — Production-ready LangGraph Streaming API
# --------------------------------------------------------------

import ast
import json
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from agent import build_agent_graph, DB_URI

# --------------------------------------------------------------
# Environment
# --------------------------------------------------------------

load_dotenv()

# --------------------------------------------------------------
# FastAPI App
# --------------------------------------------------------------

app = FastAPI(title="LangGraph Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------
# Models
# --------------------------------------------------------------

class ChatRequest(BaseModel):
    user_id: str
    thread_id: str
    message: str


# --------------------------------------------------------------
# Startup
# --------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    app.state.base_graph = build_agent_graph()


# --------------------------------------------------------------
# Core Streaming Runner
# --------------------------------------------------------------

async def run_agent_stream(
    user_id: str,
    thread_id: str,
    user_input: str,
) -> AsyncGenerator[str, None]:

    config = {
        "configurable": {
            "user_id": user_id,
            "thread_id": thread_id,
        }
    }

    messages = [HumanMessage(content=user_input)]

    tool_queries: list[str] = []
    urls: list[str] = []
    reasoning: list[str] = []
    final_answer: str | None = None

    # 🔑 critical: track boundary
    initial_message_count: int | None = None

    saver_cm = AsyncPostgresSaver.from_conn_string(DB_URI)
    store_cm = AsyncPostgresStore.from_conn_string(DB_URI)

    async with saver_cm as checkpointer, store_cm as store:
        compiled_graph = app.state.base_graph.compile(
            checkpointer=checkpointer,
            store=store,
        )

        async for chunk in compiled_graph.astream(
            {"messages": messages},
            config=config,
            stream_mode=["values", "custom"],
        ):
            # Normalize
            if isinstance(chunk, tuple):
                key, data = chunk
            elif isinstance(chunk, dict):
                key, data = "values", chunk
            else:
                continue

            # ---------------- Custom stream ----------------
            if key == "custom":
                custom_data = data.get("data")
                if custom_data:
                    yield json.dumps({
                        "type": "reasoning",
                        "data": custom_data,
                    }) + "\n"
                continue

            if key != "values":
                continue

            msgs = data.get("messages", [])

            # 🧠 FIRST values chunk = history snapshot
            if initial_message_count is None:
                initial_message_count = len(msgs)
                continue

            # ✅ ONLY process NEW messages
            new_msgs = msgs[initial_message_count:]

            for msg in new_msgs:
                if isinstance(msg, AIMessage):
                    rc = msg.additional_kwargs.get("reasoning_content")
                    if rc:
                        reasoning.append(rc)
                        yield json.dumps({
                            "type": "reasoning",
                            "data": rc,
                        }) + "\n"

                    for call in msg.tool_calls or []:
                        query = call.get("args", {}).get("query")
                        if query:
                            tool_queries.append(query)
                            yield json.dumps({
                                "type": "tool_query",
                                "query": query,
                            }) + "\n"

                    if msg.content and msg.content.strip():
                        final_answer = msg.content
                        yield json.dumps({
                            "type": "final_answer",
                            "data": final_answer,
                        }) + "\n"

                elif isinstance(msg, ToolMessage):
                    try:
                        payload = ast.literal_eval(msg.content)
                        for r in payload.get("results", []):
                            url = r.get("url")
                            if url:
                                urls.append(url)
                                yield json.dumps({
                                    "type": "url",
                                    "data": url,
                                }) + "\n"
                    except Exception:
                        pass

    yield json.dumps({
        "type": "summary",
        "final_answer": final_answer,
        "tool_queries": tool_queries,
        "urls": urls,
        "reasoning": reasoning,
    }) + "\n"


# --------------------------------------------------------------
# Endpoint
# --------------------------------------------------------------

@app.post("/chat/stream")
async def chat_stream(payload: ChatRequest):
    try:
        return StreamingResponse(
            run_agent_stream(
                payload.user_id,
                payload.thread_id,
                payload.message,
            ),
            media_type="application/json",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        ) from exc


# --------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
