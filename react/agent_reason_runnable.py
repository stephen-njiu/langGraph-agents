
import datetime
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain import hub
from langchain.agents import create_react_agent

# You can swap to another model if desired, e.g., "gemini-flash-2.5"
llm = ChatOpenAI(model="gpt-4")

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """Returns the current date and time in the specified format."""
    current_time = datetime.datetime.now()
    return current_time.strftime(format)

search_tool = TavilySearch(max_results=5)
react_prompt = hub.pull("hwchase17/react")

tools = [get_system_time, search_tool]

react_agent_runnable = create_react_agent(
    tools=tools,
    llm=llm,
    prompt=react_prompt
)

print(f"This is React prompt: {react_prompt} \n")
print(f"This is the React agent runnable: {react_agent_runnable}")