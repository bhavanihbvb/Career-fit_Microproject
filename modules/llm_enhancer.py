"""Optional environment-driven LLM helper with graceful local NLP fallback."""

from __future__ import annotations

import os
from typing import Any


def get_llm_status() -> dict[str, Any]:
    """Report whether an optional external LLM API key is configured in environment variables."""
    has_openai = bool(os.getenv("OPENAI_API_KEY", "").strip())
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if has_openai:
        return {"configured": True, "provider": "OpenAI", "mode": "Env LLM + Local NLP"}
    if has_gemini:
        return {"configured": True, "provider": "Gemini", "mode": "Env LLM + Local NLP"}
    return {"configured": False, "provider": None, "mode": "Local NLP Engine"}
