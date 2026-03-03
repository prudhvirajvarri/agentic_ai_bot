from fastapi import APIRouter, Request
from api.models.chat import ChatRequest, ChatResponse
from agents.main_agent import run_agent
from slowapi import Limiter
from slowapi.util import get_remote_address

router = APIRouter()
limiter = Limiter(key_func=get_remote_address)

@router.post("/chat", response_model=ChatResponse)
@limiter.limit("3/minute")
async def chat(request: Request, chat_request: ChatRequest):
    """
    Send a question to the Unified Agent.

    The agent will:
    - Search the personal knowledge base (Qdrant + CRAG self-correction loop)
    - Use external MCP tools (e.g., date calculations)
    - Combine results and return a final answer
    """
    answer = await run_agent(chat_request.query)
    return ChatResponse(query=chat_request.query, answer=answer)
