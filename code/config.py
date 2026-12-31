"""Settings, read from the environment (or a gitignored .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".cache"


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Real environment variables win over .env."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#") and value.strip():
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


@dataclass(frozen=True)
class Provider:
    """A service that writes answers. Both speak the same API."""

    name: str
    key_variable: str
    base_url: str | None
    model: str  # writes the answer
    check_model: str  # checks it against the articles
    sort_model: str  # decides first whether the ticket needs a person
    options: dict = field(hash=False)  # a dict can't be hashed, and _client() caches by provider


PROVIDERS = (
    Provider("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1",
             os.environ.get("GROQ_CHAT_MODEL", "openai/gpt-oss-120b"),
             os.environ.get("GROQ_CHECK_MODEL", "openai/gpt-oss-20b"),
             # Trained to apply a written policy, and has its own daily limit on the free plan.
             os.environ.get("GROQ_SORT_MODEL", "openai/gpt-oss-safeguard-20b"),
             {"temperature": 0, "seed": 7, "reasoning_effort": "low"}),
    Provider("OpenAI", "OPENAI_API_KEY", None,
             os.environ.get("OPENAI_CHAT_MODEL", "gpt-6-luna"),
             os.environ.get("OPENAI_CHECK_MODEL", "gpt-6-luna"),
             os.environ.get("OPENAI_SORT_MODEL", "gpt-6-luna"),
             {"reasoning_effort": "low"}),
)


def provider() -> Provider | None:
    """The first provider with a key, or None. TRIAGE_OFFLINE=1 turns models off,
    so that search methods can be compared without a model in the way."""
    if os.environ.get("TRIAGE_OFFLINE") == "1":
        return None
    return next((p for p in PROVIDERS if os.environ.get(p.key_variable)), None)
