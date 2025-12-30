from typing import TypedDict, Annotated
import sqlite3

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph import add_messages, StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

# Set up SQLite-based checkpointer
sqlite_conn = sqlite3.connect("checkpoint.sqlite", check_same_thread=False)
checkpointer = SqliteSaver(sqlite_conn)
# Optionally, on first run:
# checkpointer.setup()

llm = ChatGroq(model="llama-3.1-8b-instant")


class BasicChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chatbot(state: BasicChatState):
    """Call the LLM with the accumulated messages and append the response."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(BasicChatState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

app = builder.compile(checkpointer=checkpointer)

config = {
    "configurable": {
        "thread_id": "1",  # use a string id
    }
}

if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        if user_input.lower() in {"exit", "end", "quit"}:
            break

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        last = result["messages"][-1]
        print(f"AI: {getattr(last, 'content', last)}")