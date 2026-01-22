# --------------------------------------------------------------
# main.py — Production-ready LangGraph Streaming API (FIXED)
# --------------------------------------------------------------

import ast
import json
from typing import AsyncGenerator, Set, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from agent import build_agent_graph, DB_URI

load_dotenv()


# ---------------- App Setup ----------------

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


class ChatRequest(BaseModel):
    user_id: str
    thread_id: str
    message: str


@app.on_event("startup")
async def startup_event() -> None:
    app.state.base_graph = build_agent_graph()


# ---------------- Streaming Logic ----------------

async def run_agent_stream(
    user_id: str,
    thread_id: str,
    user_input: str,
) -> AsyncGenerator[str, None]:
    """
    Stream agent responses with proper deduplication and error handling.
    """

    config = {
        "configurable": {
            "user_id": user_id,
            "thread_id": thread_id,
        }
    }

    # Track what we've already sent to avoid duplicates
    seen_message_ids: Set[str] = set()
    seen_reasoning_chunks: Set[str] = set()
    seen_tool_queries: Set[str] = set()
    seen_urls: Set[str] = set()

    final_answer: str | None = None
    final_answer_sent = False
    
    # Track existing message count to identify new messages
    existing_message_count = 0

    saver_cm = AsyncPostgresSaver.from_conn_string(DB_URI)
    store_cm = AsyncPostgresStore.from_conn_string(DB_URI)

    try:
        async with saver_cm as checkpointer, store_cm as store:
            compiled_graph = app.state.base_graph.compile(
                checkpointer=checkpointer,
                store=store,
            )

            # Get existing state to load conversation history
            existing_state = await compiled_graph.aget_state(config)
            
            # Count existing messages in history
            if existing_state and existing_state.values:
                existing_messages = existing_state.values.get("messages", [])
                existing_message_count = len(existing_messages)
                
                # Mark all existing messages as seen
                for msg in existing_messages:
                    seen_message_ids.add(id(msg))

            # Create input with ONLY the new user message
            # LangGraph will automatically append this to the existing history
            input_data = {
                "messages": [HumanMessage(content=user_input)]
            }

            async for chunk in compiled_graph.astream(
                input_data,
                config=config,
                stream_mode=["values", "custom"],
            ):
                # Normalize stream chunk
                if isinstance(chunk, tuple):
                    key, data = chunk
                elif isinstance(chunk, dict):
                    key, data = "values", chunk
                else:
                    continue

                # ---------------- Custom Stream (Reasoning) ----------------
                if key == "custom":
                    custom_data = data.get("data")
                    if custom_data and custom_data not in seen_reasoning_chunks:
                        seen_reasoning_chunks.add(custom_data)
                        yield json.dumps({
                            "type": "reasoning",
                            "data": custom_data,
                        }) + "\n"
                    continue

                if key != "values":
                    continue

                msgs = data.get("messages", [])
                if not msgs:
                    continue

                # Only process NEW messages (after existing_message_count)
                new_messages = msgs[existing_message_count:]

                # Process each NEW message with proper deduplication
                for msg in new_messages:
                    # Create unique ID for this message
                    msg_id = id(msg)
                    if msg_id in seen_message_ids:
                        continue
                    seen_message_ids.add(msg_id)

                    # ---------------- AI Message ----------------
                    if isinstance(msg, AIMessage):

                        # Extract reasoning from additional_kwargs
                        reasoning_chunk = msg.additional_kwargs.get("reasoning_content")
                        if reasoning_chunk and reasoning_chunk not in seen_reasoning_chunks:
                            seen_reasoning_chunks.add(reasoning_chunk)
                            yield json.dumps({
                                "type": "reasoning",
                                "data": reasoning_chunk,
                            }) + "\n"

                        # Process tool calls
                        for call in msg.tool_calls or []:
                            tool_name = call.get("name", "unknown")
                            query = call.get("args", {}).get("query", "")
                            
                            # Create unique identifier for this tool call
                            tool_identifier = f"{tool_name}:{query}"
                            
                            if query and tool_identifier not in seen_tool_queries:
                                seen_tool_queries.add(tool_identifier)
                                yield json.dumps({
                                    "type": "tool_query",
                                    "tool": tool_name,
                                    "query": query,
                                }) + "\n"

                        # Final answer (only if content exists and not already sent)
                        if (
                            msg.content
                            and isinstance(msg.content, str)
                            and msg.content.strip()
                            and not msg.tool_calls  # No tool calls = final answer
                            and not final_answer_sent
                        ):
                            final_answer = msg.content.strip()
                            final_answer_sent = True
                            yield json.dumps({
                                "type": "final_answer",
                                "data": final_answer,
                            }) + "\n"

                    # ---------------- Tool Message ----------------
                    elif isinstance(msg, ToolMessage):
                        try:
                            # Parse tool response
                            content = msg.content
                            if isinstance(content, str):
                                payload = ast.literal_eval(content)
                            else:
                                payload = content

                            # Extract URLs from results
                            if isinstance(payload, dict):
                                for result in payload.get("results", []):
                                    url = result.get("url")
                                    if url and url not in seen_urls:
                                        seen_urls.add(url)
                                        yield json.dumps({
                                            "type": "url",
                                            "data": url,
                                        }) + "\n"
                        except Exception as e:
                            # Log but don't break streaming
                            print(f"Error parsing tool message: {e}")
                            continue

        # ---------------- Summary ----------------
        yield json.dumps({
            "type": "summary",
            "final_answer": final_answer,
            "tool_queries": list(seen_tool_queries),
            "urls": list(seen_urls),
            "reasoning_steps": len(seen_reasoning_chunks),
        }) + "\n"

    except Exception as e:
        # Stream error to client
        yield json.dumps({
            "type": "error",
            "message": str(e),
        }) + "\n"
        raise


# ---------------- API Endpoint ----------------

@app.post("/chat/stream")
async def chat_stream(payload: ChatRequest):
    """
    Stream agent responses for a given user message.
    """
    try:
        return StreamingResponse(
            run_agent_stream(
                payload.user_id,
                payload.thread_id,
                payload.message,
            ),
            media_type="application/x-ndjson",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(exc)}",
        ) from exc


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


# ---------------- Local Dev ----------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )