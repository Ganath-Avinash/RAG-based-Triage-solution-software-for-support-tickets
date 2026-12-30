"""Turning text into vectors, on this computer.

A small open model (bge-small-en-v1.5, 67 MB) runs on the CPU through ONNX. It
needs no key and no ticket text leaves the computer. The first use downloads
the model. The vectors of all articles are stored in code/vectors/, so only the
ticket itself is embedded at run time.
"""

from __future__ import annotations

import hashlib
import os
import threading

import numpy as np

import config

SHIPPED = config.REPO_ROOT / "code" / "vectors"
_model = None
_error: str | None = None
_lock = threading.Lock()


class EmbeddingsUnavailable(RuntimeError):
    """The model is not installed or could not be downloaded."""


def load():
    """The model, loaded once. A failed download is not retried in this process."""
    global _model, _error
    with _lock:
        if _model is None and _error is None:
            try:
                # Plain download from one server. The faster protocol needs more
                # servers, and hangs for minutes where a network blocks them.
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                from fastembed import TextEmbedding

                _model = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.CACHE_DIR / "models"))
            except Exception as e:
                _error = f"the embedding model could not be loaded ({type(e).__name__})"
        if _error:
            raise EmbeddingsUnavailable(_error)
        return _model


def available() -> bool:
    """Loads the model if needed, so the first call can take a while."""
    try:
        load()
        return True
    except EmbeddingsUnavailable:
        return False


def ready() -> bool:
    """True if the model is loaded already. Never waits."""
    return _model is not None


def _unit(rows) -> np.ndarray:
    m = np.asarray(list(rows), dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)  # then a dot product is the cosine


def embed_query(text: str) -> np.ndarray:
    return _unit(load().query_embed([text]))[0]


def embed_corpus(texts: list[str]) -> np.ndarray:
    """Vectors for all chunks. The file name is a hash of the model and every
    text, so changed articles can never be searched with old vectors."""
    key = hashlib.sha256("\0".join([config.EMBED_MODEL, *texts]).encode()).hexdigest()[:16]
    for folder in (SHIPPED, config.CACHE_DIR / "vectors"):
        if (folder / f"{key}.npy").exists():
            return np.load(folder / f"{key}.npy").astype(np.float32)
    print(f"Embedding {len(texts)} article sections once. This takes a few minutes.", flush=True)
    # Similar lengths together: a batch is padded to its longest text.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    rows = _unit(load().embed([texts[i] for i in order], batch_size=32))
    matrix = np.empty_like(rows)
    matrix[order] = rows
    folder = config.CACHE_DIR / "vectors"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{key}.npy", matrix.astype(np.float16))  # half the size, same ranking
    return matrix
