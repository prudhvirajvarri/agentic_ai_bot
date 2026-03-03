import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from core.logger import logger

def get_llm(temperature: float = 0.0):
    """
    Returns the appropriate LLM based on available API keys.
    Prefers Gemini if keys are present, otherwise falls back to Groq (qwen-2.5-32b).
    """
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        logger.info("llm_selected", provider="google", model="gemini-2.5-flash")
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)
    elif os.getenv("GROQ_API_KEY"):
        logger.info("llm_selected", provider="groq", model="qwen/qwen3-32b")
        # Groq model string for Qwen 2.5 32B is typically "qwen-2.5-32b"
        return ChatGroq(model="qwen/qwen3-32b", temperature=temperature)
    else:
        raise ValueError("No API key found. Please set GOOGLE_API_KEY or GROQ_API_KEY in the .env file.")
