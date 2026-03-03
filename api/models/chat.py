from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    """The incoming chat request from the client."""
    query: str = Field(
        ...,
        min_length=1,
        description="The user's question or instruction for the agent.",
        examples=["What is the emergency override code for Project Nexus?"],
    )

class ChatResponse(BaseModel):
    """The agent's response to the client."""
    query: str = Field(description="The original query that was sent.")
    answer: str = Field(description="The agent's final answer.")
