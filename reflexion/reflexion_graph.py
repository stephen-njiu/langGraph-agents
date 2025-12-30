"""Reflexion Graph using StateGraph (modern LangGraph API).

Uses StateGraph + add_messages reducer.
"""

from typing import Annotated, List
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from chains import revisor_chain, first_responder_chain
from execute_tool import execute_tools


# ---------------------------------------------------------------------------
# State definition: messages list with add_messages reducer for append
# ---------------------------------------------------------------------------
class ReflexionState(dict):
    """State for the Reflexion agent."""
    messages: Annotated[List[BaseMessage], add_messages]


MAX_ITERATIONS = 2


# ---------------------------------------------------------------------------
# Node wrappers (chains expect {"messages": ...} and return a message)
# ---------------------------------------------------------------------------
def draft_node(state: ReflexionState):
    """First responder generates initial answer with tool calls."""
    result = first_responder_chain.invoke({"messages": state["messages"]})
    return {"messages": [result]}


def execute_tools_node(state: ReflexionState):
    """Execute tools based on the last message's tool_calls."""
    tool_messages = execute_tools(state["messages"])
    # execute_tools may return a list of ToolMessages or a single one
    if isinstance(tool_messages, list):
        return {"messages": tool_messages}
    return {"messages": [tool_messages]}


def revisor_node(state: ReflexionState):
    """Revisor refines the answer based on tool observations."""
    result = revisor_chain.invoke({"messages": state["messages"]})
    return {"messages": [result]}


# ---------------------------------------------------------------------------
# Conditional edge: loop until MAX_ITERATIONS tool visits
# ---------------------------------------------------------------------------
def event_loop(state: ReflexionState) -> str:
    count_tool_visits = sum(isinstance(m, ToolMessage) for m in state["messages"])
    if count_tool_visits > MAX_ITERATIONS:
        return END
    return "execute_tools"


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------
builder = StateGraph(ReflexionState)

builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools_node)
builder.add_node("revisor", revisor_node)

builder.add_edge(START, "draft")
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revisor")
builder.add_conditional_edges("revisor", event_loop, ["execute_tools", END])

app = builder.compile()

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
print(app.get_graph().draw_mermaid())

initial_state = {
    "messages": [HumanMessage(content="Write about how small business can leverage AI to grow")]
}
response = app.invoke(initial_state)

# Extract final answer from last message with tool_calls
final_message = response["messages"][-1]
if hasattr(final_message, "tool_calls") and final_message.tool_calls:
    print(final_message.tool_calls[0]["args"].get("answer", final_message.content))
else:
    print(final_message.content)

print(response, "response")