"""Settings, read from the environment (or a gitignored .env file)."""

from __future__ import annotations

import os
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

CHAT_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-6-luna")
EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def has_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))
