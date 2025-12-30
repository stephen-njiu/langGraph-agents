# ReAct Agentic Pattern

> **ReAct** = **Re**asoning + **Act**ing

## What is ReAct?

ReAct is an agentic design pattern in which a language model **alternates between reasoning steps and tool actions** in a loop until it can produce a final answer. The loop looks like this:

1. **Reason** – The LLM thinks about the current state, decides what information is missing, and chooses the next action.
2. **Act** – The LLM emits a tool call (search, calculator, API, database, etc.).
3. **Observe** – The tool result is fed back as a new message.
4. Repeat until no more tool calls are needed → deliver the **final answer**.

### Why ReAct?

| Benefit              | Explanation                                                               |
| -------------------- | ------------------------------------------------------------------------- |
| **Grounded answers** | Tools provide up-to-date or domain-specific data the LLM doesn't have.    |
| **Transparency**     | Reasoning traces make it easier to debug and audit agent behavior.        |
| **Flexibility**      | The agent decides _which_ tools to use and _when_—no hard-coded pipeline. |

---

## How ReAct Works (Step-by-Step Example)

**User Prompt:** _"Find the current best-selling wireless headphones and check stock."_

| Step | Type             | Content                                                                                        |
| ---- | ---------------- | ---------------------------------------------------------------------------------------------- |
| 1    | **Reasoning**    | "Popularity changes often; I should search."                                                   |
| 2    | **Action**       | `search_products("wireless headphones")`                                                       |
| 3    | **Observation**  | Tool returns: _"Top result: WH-1000XM5"_                                                       |
| 4    | **Reasoning**    | "Now I need to verify availability."                                                           |
| 5    | **Action**       | `check_inventory("WH-1000XM5")`                                                                |
| 6    | **Observation**  | Tool returns: _"10 units in stock"_                                                            |
| 7    | **Final Answer** | "The most popular wireless headphones are the Sony WH-1000XM5, currently in stock (10 units)." |

---

## Classic ReAct Prompt Template

```
Answer the following questions as best as you can. You have access to the following tools:
{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
```

---

## Key Components

### 1. `create_react_agent`

- Takes each tool's **name** and **description**.
- Formats them into a standardized way the LLM can understand.
- Inserts them into specific placeholders in the ReAct prompt template.
- Makes the LLM call, takes the LLM's response, and parses it.

### 2. `AgentExecutor` (Legacy) / LangGraph Loop

- Receives the user's question and feeds it to the agent.
- Identifies which tool to run based on the agent's output (`AgentAction`) or stops if `AgentFinish`.
- Executes the tool and captures the result.
- Feeds the result back to the agent for the next decision.
- Continues this loop until the agent produces an `AgentFinish`.
- Returns the final answer to the user.

---

## Implementing ReAct in LangGraph (Python)

LangGraph models agents as **graphs** of nodes (steps) and edges (transitions). The canonical ReAct agent has three pieces:

1. **LLM Node** – calls the model (with tools bound).
2. **Tool Node** – executes any tool calls the model emitted.
3. **Conditional Edge** – routes back to the LLM node if tools were called, or ends if not.

### Minimal Code

```python
from typing import Literal
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# ---------- 1. Define Tools ----------
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

tools = [add, multiply]
tools_by_name = {t.name: t for t in tools}

# ---------- 2. Bind Tools to LLM ----------
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)

# ---------- 3. Define Nodes ----------
def llm_call(state: MessagesState):
    """LLM decides whether to call a tool or produce a final answer."""
    return {
        "messages": [
            llm_with_tools.invoke(
                [SystemMessage(content="You are a helpful assistant.")]
                + state["messages"]
            )
        ]
    }

def tool_node(state: MessagesState):
    """Execute the tool calls emitted by the LLM."""
    results = []
    for tc in state["messages"][-1].tool_calls:
        observation = tools_by_name[tc["name"]].invoke(tc["args"])
        results.append(ToolMessage(content=str(observation), tool_call_id=tc["id"]))
    return {"messages": results}

# ---------- 4. Define Routing ----------
def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    last = state["messages"][-1]
    if last.tool_calls:
        return "tool_node"
    return END

# ---------- 5. Build Graph ----------
builder = StateGraph(MessagesState)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "llm_call")

agent = builder.compile()

# ---------- 6. Run ----------
result = agent.invoke({"messages": [HumanMessage(content="What is 3 + 4 then multiplied by 2?")]})
for m in result["messages"]:
    m.pretty_print()
```

### Graph Visualization (Mermaid)

```mermaid
graph TD
    __start__ --> llm_call
    llm_call -->|tool_calls| tool_node
    llm_call -->|no tool_calls| __end__
    tool_node --> llm_call
```

---

## Using the Prebuilt `create_react_agent` Helper

LangGraph ships with a convenience function that builds the above graph automatically:

```python
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
tools = [add, multiply]

agent = create_react_agent(llm, tools)
result = agent.invoke({"messages": [("user", "Add 10 and 5, then multiply by 3")]})
print(result["messages"][-1].content)
```

> **Note:** In LangChain v1+ the recommended high-level API is `create_agent()` (which is built on LangGraph's `create_react_agent` under the hood).

---

## Key Advantages of Using LangGraph for ReAct

| Advantage             | Explanation                                                                    |
| --------------------- | ------------------------------------------------------------------------------ |
| **Transparency**      | LangGraph turns the hidden "black box" loop into a visible, editable workflow. |
| **Customization**     | You can add custom nodes, modify the flow, or insert additional logic.         |
| **Persistence**       | Built-in checkpointing lets conversations survive restarts.                    |
| **Streaming**         | Stream tokens, tool calls, and reasoning traces in real-time.                  |
| **Human-in-the-loop** | Pause agent execution for human approval before sensitive actions.             |

### Reason Node vs Act Node

- The **Reason** node does what `create_react_agent` did internally—it thinks and decides.
- If the Reason node outputs an `AgentAction`, the **Act** node executes the tool.
- Results from the tool flow back to the Reason node for the next decision.
- When the agent has the final answer, it takes the right path to **END**.
- This visualization makes the "black box" of `AgentExecutor` transparent and modifiable.

---

## Best Practices

| Practice                  | Why                                                     |
| ------------------------- | ------------------------------------------------------- |
| **Limit iterations**      | Add a max-steps guard to prevent infinite loops.        |
| **Stream tokens**         | Use `agent.stream()` to show progress in real time.     |
| **Add human-in-the-loop** | Pause before sensitive tool calls for user approval.    |
| **Persist state**         | Enable checkpointing so conversations survive restarts. |
| **Trace with LangSmith**  | Observe reasoning steps, latencies, and tool outputs.   |

---

## Further Reading

- [LangGraph Workflows and Agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [Build a custom RAG agent](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- [Test a ReAct agent with Pytest](https://docs.langchain.com/langsmith/test-react-agent-pytest)
- Original ReAct paper: _Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022)_

---

_Last updated: December 2025_
