"""LLM configuration. The model name lives in ONE place (override with GEMINI_MODEL in .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_TIMEOUT_S = 60
LLM_RETRIES = 2


def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=MODEL, timeout=LLM_TIMEOUT_S, max_retries=LLM_RETRIES)
