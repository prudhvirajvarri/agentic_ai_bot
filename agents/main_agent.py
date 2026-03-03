from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from tenacity import retry, wait_exponential, stop_after_attempt
from core.logger import logger

from agents.crag import run_crag

# 1. Define the State
class AgentState(TypedDict):
    """The state of our graph. Holds the conversation history."""
    messages: Annotated[list, add_messages]

# 2. Create the Deep Research Tool (Powered by CRAG Sub-Graph)
@tool
@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
def deep_research_memory(query: str) -> str:
    """Searches the personal knowledge base using a self-correcting reasoning loop. 
    Use this tool whenever you need specific factual information about Project Nexus, 
    override codes, or users' personal files. Provide a clear, detailed query."""

    logger.info("delegating_to_crag_subgraph", query=query)
    final_answer = run_crag(query)
    return final_answer

# ---------------------------------------------------------
# Sprint 6.1: The Unified OS
# ---------------------------------------------------------
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from core.llm import get_llm
from langchain_core.messages import HumanMessage

async def run_agent(query: str) -> str:
    """
    Runs the unified agent with the given query.
    Connects to the MCP server, loads tools dynamically,
    builds the LangGraph, and returns the final answer as a string.
    """
    # Define how to start and connect to the MCP server
    server_params = StdioServerParameters(
        command="python3", 
        args=["services/mcp_server.py"]
    )
    
    # Context managers to handle connection lifecycle automatically
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # 1. Initialize the connection
            await session.initialize()
            
            # 2. Dynamically load the tools from the server!
            mcp_tools = await load_mcp_tools(session)
            logger.info("mcp_tools_loaded", count=len(mcp_tools))
            
            # 3. Combine the CRAG-powered memory tool with external MCP tools
            all_tools = [deep_research_memory] + mcp_tools
            
            # Initialize LLM and bind the combined toolset
            llm = get_llm(temperature=0)
            llm_with_tools = llm.bind_tools(all_tools)
            
            # Define Graph Nodes as async functions
            @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
            async def call_model(state: AgentState):
                """Invokes the LLM asynchronously with the bound tools."""
                response = await llm_with_tools.ainvoke(state["messages"])
                return {"messages": [response]}
            
            
            tool_node = ToolNode(all_tools)
            
            # Build the graph
            workflow = StateGraph(AgentState)
            workflow.add_node("agent", call_model)
            workflow.add_node("tools", tool_node)
            workflow.add_edge(START, "agent")
            workflow.add_conditional_edges("agent", tools_condition)
            workflow.add_edge("tools", "agent")
            app = workflow.compile()
            
            # Invoke the graph asynchronously
            responses = await app.ainvoke({"messages": [HumanMessage(content=query)]})
            
            final_content = responses["messages"][-1].content
            if isinstance(final_content, list):
                return final_content[0]['text']
            else:
                return final_content

if __name__ == "__main__":
    import asyncio
    # CLI test
    test_query = "What is the emergency code for Project Nexus, and also how many days are there between 2026-05-01 and 2026-05-10?"
    print(f"\n[Human]: {test_query}\n")
    result = asyncio.run(run_agent(test_query))
    print(f"\n[Final Output]: {result}\n")
