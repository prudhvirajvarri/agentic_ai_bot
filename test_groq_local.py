import asyncio
from agents.main_agent import run_agent
import logging

logging.getLogger("httpx").setLevel(logging.WARNING)

async def main():
    try:
        query = "Who is the Chief Engineer of Project Nexus, and what is the emergency override code?"
        print(f"User Query: {query}")
        result = await run_agent(query)
        print(f"\n[Final Agent Answer]:\n{result}")
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
