from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp")
prompt = "Explain the theory of relativity in simple terms."
result = model.invoke(prompt)

print(result.content)
