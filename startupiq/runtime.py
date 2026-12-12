"""Session-only API keys and client construction.

Keys are entered in the UI and live only in memory for the session. They are never written to
disk or logs, never shown in error messages, and are sent only to Google (Gemini) and Tavily.
"""
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Tuple

from . import agents as A
from .llm import DEFAULT_MODEL, GeminiLLM, GuardedLLM, LLMError
from .research import TavilySearch


@dataclass(frozen=True)
class Keys:
    gemini: str = field(default="", repr=False)
    tavily: str = field(default="", repr=False)


def mask_key(key: str) -> str:
    key = (key or "").strip()
    return "" if not key else (key[:4] + "…" + key[-3:] if len(key) > 10 else "•" * len(key))


def key_problems(keys: Keys) -> List[str]:
    """Format checks only. These cost nothing and never contact a service."""
    out = []
    g, t = keys.gemini.strip(), keys.tavily.strip()
    if not g:
        out.append("Enter your Gemini API key.")
    elif len(g) < 20 or re.search(r"\s", g):
        out.append("The Gemini key looks incomplete. Copy the whole key from Google AI Studio.")
    elif not g.startswith("AIza"):
        out.append("Gemini keys usually start with 'AIza'. Check that you pasted the Gemini key.")
    if not t:
        out.append("Enter your Tavily API key.")
    elif len(t) < 12 or re.search(r"\s", t):
        out.append("The Tavily key looks incomplete. Copy the whole key from your Tavily dashboard.")
    elif not t.startswith("tvly-"):
        out.append("Tavily keys usually start with 'tvly-'. Check that you pasted the Tavily key.")
    return out


def keys_from_env() -> Keys:
    return Keys(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "",
                os.environ.get("TAVILY_API_KEY") or "")


def list_models(gemini_key: str) -> Tuple[List[str], Optional[str]]:
    """Models this key can use for generateContent. Listing uses no generation quota."""
    try:
        from google import genai
        client = genai.Client(api_key=gemini_key.strip())
        names = [m.name.removeprefix("models/") for m in client.models.list()
                 if "generateContent" in (getattr(m, "supported_actions", None) or [])
                 and m.name.removeprefix("models/").startswith("gemini")]
        return sorted(set(names)), None
    except Exception as e:
        return [], f"Google did not accept this key ({type(e).__name__}). Check it and try again."


def test_tavily(tavily_key: str) -> Optional[str]:
    """Runs one search (costs 1 Tavily credit). Returns an error message or None."""
    try:
        TavilySearch(tavily_key.strip()).search("startup market size", 1)
        return None
    except Exception as e:
        return f"Tavily did not accept this key ({type(e).__name__}). Check it and your credits."
test_tavily.__test__ = False   # not a pytest test


def make_deps(keys: Keys, model: Optional[str] = None, rpm: int = 10, rpd: int = 250) -> A.Deps:
    problems = key_problems(keys)
    if problems:
        raise LLMError(problems[0])
    llm = GuardedLLM(GeminiLLM(api_key=keys.gemini.strip(), model=model or DEFAULT_MODEL), rpm=rpm, rpd=rpd)
    return A.Deps(llm=llm, search=TavilySearch(keys.tavily.strip()), today=date.today())
