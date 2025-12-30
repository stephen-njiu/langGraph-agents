"""
Reflection Agent for Twitter Posts using StateGraph + Gemini LLM

This single file includes:
- Prompt definitions for generation and reflection
- LLM chains using ChatGoogleGenerativeAI
- StateGraph orchestration for iterative tweet improvement
"""

from typing import List, TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# -----------------------------
# Prompt templates & LLM chains
# -----------------------------
generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
            " Generate the best tweet possible for the user's request."
            " If the user provides critique, respond with a revised version of your previous attempts."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a viral twitter influencer grading a tweet."
            " Generate critique and recommendations for the user's tweet."
            " Always provide detailed recommendations including length, virality, style, etc."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Create chains
generation_chain = generation_prompt | llm
reflection_chain = reflection_prompt | llm

# -----------------------------
# State definition for StateGraph
# -----------------------------
class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

GENERATE = "generate"
REFLECT = "reflect"

builder = StateGraph(ChatState)

# -----------------------------
# Node definitions
# -----------------------------
def generate_node(state: ChatState):
    """Generate AI tweet, ensure last message is Human for Gemini."""
    msgs = state["messages"]
    if not msgs or isinstance(msgs[-1], AIMessage):
        msgs = msgs + [HumanMessage(content="Please generate the next improved tweet.")]
    result = generation_chain.invoke({"messages": msgs})
    
    if isinstance(result, BaseMessage):
        return {"messages": [result]}
    if isinstance(result, list):
        return {"messages": [m for m in result if isinstance(m, BaseMessage)]}
    return {"messages": [AIMessage(content=str(result))]}

def reflect_node(state: ChatState):
    """Generate human-like critique from AI output for next round."""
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

# -----------------------------
# Add nodes and edges
# -----------------------------
builder.add_node(GENERATE, generate_node)
builder.add_node(REFLECT, reflect_node)
builder.set_entry_point(GENERATE)

def should_continue(state: ChatState):
    """Stop after 6 messages (initial + generated + reflections)."""
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_continue)
builder.add_edge(REFLECT, GENERATE)

# -----------------------------
# Compile graph
# -----------------------------
app = builder.compile()
print("StateGraph Structure:")
print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

# -----------------------------
# Example invocation
# -----------------------------
if __name__ == "__main__":
    initial_state = {"messages": [HumanMessage(content="What was the final result of Man U vs Everton on their latest match?")]}
    response_state = app.invoke(initial_state)
    
    print("\n--- Final Messages in State ---")
    for idx, msg in enumerate(response_state["messages"], 1):
        role = "Human" if isinstance(msg, HumanMessage) else "AI"
        print(f"{idx}. [{role}]: {msg.content}")
