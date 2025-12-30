"""Reflection Agent using StateGraph.

Replaces deprecated MessageGraph (deprecated in langgraph 1.0.0) with StateGraph
and an explicit `messages` key in the state.
"""

from typing import List, TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from chains import generation_chain, reflection_chain

load_dotenv()

# State definition: a dict with an append-only list of messages
class ChatState(TypedDict):
    # Use add_messages so StateGraph appends instead of overwriting.
    messages: Annotated[List[BaseMessage], add_messages]

GENERATE = "generate"
REFLECT = "reflect"

builder = StateGraph(ChatState)

def generate_node(state: ChatState):
    """Append AI tweet. Ensure last pre-invoke message is Human for Gemini."""
    msgs = state["messages"]
    if not msgs or isinstance(msgs[-1], AIMessage):
        # Inject a neutral user request if last isn't Human
        msgs = msgs + [HumanMessage(content="Please generate the next improved tweet.")]
    result = generation_chain.invoke({"messages": msgs})
    if isinstance(result, BaseMessage):
        return {"messages": [result]}
    if isinstance(result, list):
        return {"messages": [m for m in result if isinstance(m, BaseMessage)]}
    return {"messages": [AIMessage(content=str(result))]}

def reflect_node(state: ChatState):
    """Append Human critique request + AI critique converted back to Human for next round."""
    msgs = state["messages"]
    if not msgs or isinstance(msgs[-1], AIMessage):
        last_ai = msgs[-1].content if msgs and isinstance(msgs[-1], AIMessage) else "(no previous AI tweet)"
        msgs = msgs + [HumanMessage(content=f"Critique and improve: {last_ai}")]
    response = reflection_chain.invoke({"messages": msgs})
    if isinstance(response, BaseMessage):
        critique_text = response.content
    elif isinstance(response, list) and response and isinstance(response[0], BaseMessage):
        critique_text = "\n".join(m.content for m in response if hasattr(m, "content"))
    else:
        critique_text = getattr(response, "content", str(response))
    return {"messages": [HumanMessage(content=critique_text)]}

builder.add_node(GENERATE, generate_node)
builder.add_node(REFLECT, reflect_node)
builder.set_entry_point(GENERATE)

def should_continue(state: ChatState):
    # Stop after a certain number of total messages (initial + generated + reflections)
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_continue)
builder.add_edge(REFLECT, GENERATE)

app = builder.compile()
print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

# Invoke with an initial state dict containing messages list
initial_state = {"messages": [HumanMessage(content="What was the final res of man u vs everton?")]}
response_state = app.invoke(initial_state)
print(response_state)