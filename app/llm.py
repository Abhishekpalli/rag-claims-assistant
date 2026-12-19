"""Claude via LangChain. ANTHROPIC_API_KEY comes from the environment or a git-ignored .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def get_llm():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env)")
    from langchain_anthropic import ChatAnthropic

    # No temperature: current Claude models reject sampling parameters.
    return ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"), max_tokens=8000,
                         timeout=180, max_retries=2)
