from typing import TypedDict, Annotated, Optional
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import json
from uuid import uuid4
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# Initialize memory saver for checkpointing
memory = MemorySaver()

class State(TypedDict):
    messages: Annotated[list, add_messages]



# Use TavilySearch from langchain_tavily, avoid deprecated TavilySearchResults
search_tool = TavilySearch(max_results=5)
tools = [search_tool]

llm = ChatGroq(model="llama-3.1-8b-instant")
llm_with_tools = llm.bind_tools(tools=tools)

# async def model(state: State):

# Agentic node: Model step
async def model(state: State, writer=None):
    if writer:
        writer({"type": "progress", "stage": "thinking", "message": "Model is reasoning..."})
    result = await llm_with_tools.ainvoke(state["messages"])
    if writer:
        writer({"type": "progress", "stage": "model_done", "message": "Model finished reasoning."})
    return {"messages": [result]}

# async def tools_router(state: State):

# Router: decide next node
async def tools_router(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        return "tool_node"
    return END
    
async def tool_node(state):
    """Custom tool node that handles tool calls from the LLM."""

# Agentic node: Search tool step
async def tool_node(state, writer=None):
    tool_calls = state["messages"][-1].tool_calls
    tool_messages = []
    search_tool_name = getattr(search_tool, "name", "tavily_search_results_json")
    if writer:
        writer({"type": "progress", "stage": "searching", "message": "Searching for information..."})
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        if tool_name == search_tool_name:
            search_results = await search_tool.ainvoke(tool_args)
            if writer:
                writer({"type": "progress", "stage": "search_done", "message": f"Found {len(search_results) if hasattr(search_results, '__len__') else 'some'} results."})
            tool_message = ToolMessage(
                content=str(search_results),
                tool_call_id=tool_id,
                name=tool_name
            )
            tool_messages.append(tool_message)
    return {"messages": tool_messages}

# Agentic node: Validate answer
async def validate_node(state, writer=None):
    # Use LLM to validate if the answer is relevant
    last_message = state["messages"][-1]
    question = None
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            question = msg.content
            break
    if writer:
        writer({"type": "progress", "stage": "validating", "message": "Validating the answer..."})
    # Simple validation: ask LLM if answer is relevant
    validation_prompt = f"Is the following answer relevant to the question?\nQuestion: {question}\nAnswer: {getattr(last_message, 'content', str(last_message))}"
    validation_llm = ChatGroq(model="llama-3.1-8b-instant")
    validation_result = await validation_llm.ainvoke([HumanMessage(content=validation_prompt)])
    if writer:
        writer({"type": "progress", "stage": "validation_done", "message": f"Validation result: {validation_result.content}"})
    return {"messages": [validation_result]}

# Agentic node: Summarize results (optional)
async def summarize_node(state, writer=None):
    if writer:
        writer({"type": "progress", "stage": "summarizing", "message": "Summarizing the answer..."})
    summary_llm = ChatGroq(model="llama-3.1-8b-instant")
    summary_prompt = f"Summarize the following answer for the user:\n{getattr(state['messages'][-1], 'content', str(state['messages'][-1]))}"
    summary_result = await summary_llm.ainvoke([HumanMessage(content=summary_prompt)])
    if writer:
        writer({"type": "progress", "stage": "summary_done", "message": "Summary complete."})
    return {"messages": [summary_result]}

graph_builder = StateGraph(State)


# Build agentic graph
graph_builder = StateGraph(State)
graph_builder.add_node("model", model)
graph_builder.add_node("tool_node", tool_node)
graph_builder.add_node("validate_node", validate_node)
graph_builder.add_node("summarize_node", summarize_node)
graph_builder.set_entry_point("model")
graph_builder.add_conditional_edges("model", tools_router)
graph_builder.add_edge("tool_node", "validate_node")
graph_builder.add_edge("validate_node", "summarize_node")
graph_builder.add_edge("summarize_node", END)
graph = graph_builder.compile(checkpointer=memory)

graph = graph_builder.compile(checkpointer=memory)

app = FastAPI()

# Add CORS middleware with settings that match frontend requirements
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"], 
    expose_headers=["Content-Type"], 
)

def serialise_ai_message_chunk(chunk): 
    if(isinstance(chunk, AIMessageChunk)):
        return chunk.content
    else:
        raise TypeError(
            f"Object of type {type(chunk).__name__} is not correctly formatted for serialisation"
        )

async def generate_chat_responses(message: str, checkpoint_id: Optional[str] = None):
    is_new_conversation = checkpoint_id is None
    if is_new_conversation:
        new_checkpoint_id = str(uuid4())
        config = {"configurable": {"thread_id": new_checkpoint_id}}
        events = graph.astream_events(
            {"messages": [HumanMessage(content=message)]},
            version="v2",
            config=config
        )
        yield f"data: {{\"type\": \"checkpoint\", \"checkpoint_id\": \"{new_checkpoint_id}\"}}\n\n"
    else:
        config = {"configurable": {"thread_id": checkpoint_id}}
        events = graph.astream_events(
            {"messages": [HumanMessage(content=message)]},
            version="v2",
            config=config
        )

    async for event in events:
        event_type = event["event"]
        # Progress events from agentic nodes
        if event_type == "on_progress":
            progress = event["data"]
            yield f"data: {{\"type\": \"progress\", \"stage\": \"{progress.get('stage', '')}\", \"message\": \"{progress.get('message', '')}\"}}\n\n"
        elif event_type == "on_chat_model_stream":
            chunk_content = serialise_ai_message_chunk(event["data"]["chunk"])
            safe_content = chunk_content.replace("'", "\\'").replace("\n", "\\n")
            yield f"data: {{\"type\": \"content\", \"content\": \"{safe_content}\"}}\n\n"
        elif event_type == "on_chat_model_end":
            tool_calls = event["data"]["output"].tool_calls if hasattr(event["data"]["output"], "tool_calls") else []
            search_calls = [call for call in tool_calls if call["name"] == "tavily_search_results_json"]
            if search_calls:
                search_query = search_calls[0]["args"].get("query", "")
                safe_query = search_query.replace('"', '\\"').replace("'", "\\'").replace("\n", "\\n")
                yield f"data: {{\"type\": \"search_start\", \"query\": \"{safe_query}\"}}\n\n"
        elif event_type == "on_tool_end" and event["name"] == "tavily_search_results_json":
            output = event["data"]["output"]
            if isinstance(output, list):
                urls = []
                for item in output:
                    if isinstance(item, dict) and "url" in item:
                        urls.append(item["url"])
                urls_json = json.dumps(urls)
                yield f"data: {{\"type\": \"search_results\", \"urls\": {urls_json}}}\n\n"
        # Optionally handle validation and summary events here
    yield f"data: {{\"type\": \"end\"}}\n\n"

@app.get("/chat_stream/{message}")
async def chat_stream(message: str, checkpoint_id: Optional[str] = Query(None)):
    return StreamingResponse(
        generate_chat_responses(message, checkpoint_id), 
        media_type="text/event-stream"
    )

# SSE - server-sent events 