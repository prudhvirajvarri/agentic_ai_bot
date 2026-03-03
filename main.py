from fastapi import FastAPI
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from api.routers import chat, health

# ---------------------------------------------------------
# Rate Limiting Configuration
# ---------------------------------------------------------
limiter = Limiter(key_func=get_remote_address)

# ---------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------

app = FastAPI(
    title="PersonalOS Agent API",
    description="REST API for the Unified Agentic AI Operating System. "
                "Supports knowledge retrieval (CRAG), date calculations (MCP), "
                "and general LLM reasoning via a single chat endpoint.",
    version="1.0.0",
)

# Add state limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------
# Include Routers
# ---------------------------------------------------------

app.include_router(health.router, tags=["System Options"])
app.include_router(chat.router, tags=["AI Agents"])

# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)