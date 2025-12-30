from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

load_dotenv()

class BasicChatBot(TypedDict):
    messages: Annotated[list, add_messages]

search_tool = TavilySearch(
    max_results=2,
)
tools = [search_tool]

llm = ChatGroq(model="llama-3.1-8b-instant")

llm_with_tools = llm.bind_tools(tools=tools)


def chatbot(state: BasicChatBot):
    """Main chatbot node.

    Invokes the LLM with bound tools on the current messages list and
    appends the model response to `messages` via the add_messages reducer.
    """
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def tools_router(state: BasicChatBot):
    """Route to tool node if the last model message requested tools.

    If the last message has tool_calls, we go to "tool_node". Otherwise the
    graph ends and returns the accumulated messages.
    """
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tool_node"
    return END
    

tool_node = ToolNode(tools=tools)

graph = StateGraph(BasicChatBot)

graph.add_node("chatbot", chatbot)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("chatbot")

graph.add_conditional_edges("chatbot", tools_router)
graph.add_edge("tool_node", "chatbot")

app = graph.compile()

while True: 
    user_input = input("User: ")
    if(user_input in ["exit", "end"]):
        break
    else: 
        result = app.invoke({"messages": [HumanMessage(content=user_input)]})

        # Print just the latest assistant message for a cleaner chat UX
        last = result["messages"][-1]
        print(f"Assistant: {getattr(last, 'content', last)}")




