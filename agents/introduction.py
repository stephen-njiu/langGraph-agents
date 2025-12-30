from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

# -------------------- Tools --------------------
search_tool = TavilySearch(search_depth='advanced')
tools_names = [search_tool.name]

# -------------------- LLM --------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# -------------------- Agent --------------------
# Create an agent with self-planning instructions
system_prompt = f"""
You are a professional helpful agent. 
Your task is to answer questions accurately.
You have access to the following tools: {', '.join(tools_names)}.

Rules:
1. Plan the steps needed to get the answer before acting.
2. You may iterate and refine your steps to verify the answer.
3. Only stop when you have verified the answer.
"""

agent = create_agent(llm, tools=[search_tool], system_prompt=system_prompt)

if __name__ == "__main__":    
    user_input = "Give me elon latest tweet"
    
    inputs = {"messages": [{"role": "user", "content": user_input}]}
    
    print("\n⏳ Agent reasoning and streaming output:\n")
    for chunk in agent.stream(inputs, stream_mode="updates"):
        print(chunk)
