import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import os

async def main():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    try:
        response = await llm.ainvoke([HumanMessage(content="Hello")])
        print(response.content)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
