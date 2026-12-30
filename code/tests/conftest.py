import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Tests never call OpenAI, even on a computer that has a key."""
    monkeypatch.setattr(llm, "available", lambda: False)
