import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agents.main_agent import run_agent

async def main():
    try:
        query = "Search arxiv for the latest papers on Corrective RAG"
        print(f"Running agent for: {query}")
        result = await run_agent(query)
        print(f"Result: {result}")
    except Exception as e:
        import traceback
        if hasattr(e, 'last_attempt') and e.last_attempt:
            print("Root Cause Exception:")
            traceback.print_exception(type(e.last_attempt.exception()), e.last_attempt.exception(), e.last_attempt.exception().__traceback__)
        else:
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
