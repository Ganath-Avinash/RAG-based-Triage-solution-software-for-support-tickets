import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import embeddings
import llm


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Tests never call a model or download one, even on a computer that has a key."""
    monkeypatch.setattr(llm, "available", lambda: False)
    monkeypatch.setattr(embeddings, "available", lambda: False)
    monkeypatch.setattr(embeddings, "ready", lambda: False)
    monkeypatch.setattr("retriever.warm_up", lambda: None)
