"""Search over the chunks: BM25, dense embeddings, and both fused (hybrid)."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

import config
import llm
from corpus import COMPANIES, Chunk, build_chunks
from router import DISPLAY
from textutil import surface_matches, tokenize

RETRIEVERS = ("bm25", "dense", "hybrid")
RRF_K = 60  # the constant from the original RRF paper

# Two adjustments, chosen on the 10 labelled sample tickets.
SUBJECT_WEIGHT = 2.0  # the subject is the customer's own summary of a long ticket
RELEASE_NOTE_WEIGHT = 0.7  # they mention every feature, but rarely explain one


class BM25:
    """Okapi BM25 over an inverted index.

    score(query, chunk) = sum over query terms of
        idf(term) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * chunk_len / avg_len))

    - idf: a rare term ("SCIM") counts more than a common one ("test").
    - K1: the tenth repeat of a word adds much less than the first.
    - B: long chunks are penalised, as they contain more words by chance.
    """

    K1, B = 1.5, 0.75

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(len(chunks))
        for i, c in enumerate(chunks):
            tokens = tokenize(c.search_text)
            lengths[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings[term].append((i, tf))
        self.postings = {t: (np.array([p[0] for p in ps]), np.array([p[1] for p in ps])) for t, ps in postings.items()}
        self.norm = self.K1 * (1 - self.B + self.B * lengths / max(lengths.mean(), 1))
        self.weight = np.array([RELEASE_NOTE_WEIGHT if "release-notes" in c.chunk_id else 1.0 for c in chunks])

    def idf(self, term: str) -> float:
        df = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))

    def search(self, terms: list[str], k: int, emphasis: frozenset[str] = frozenset()) -> list[tuple[Chunk, float]]:
        scores = np.zeros(len(self.chunks))
        for t in set(terms):
            if t in self.postings:
                ids, tf = self.postings[t]
                weight = self.idf(t) * (SUBJECT_WEIGHT if t in emphasis else 1)
                scores[ids] += weight * tf * (self.K1 + 1) / (tf + self.norm[ids])
        scores *= self.weight
        # Stable sort: equal scores keep corpus order, so runs are repeatable.
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def coverage(self, terms: list[str], chunk: Chunk) -> float:
        """Share of the query's meaning found in a chunk, 0 to 1.

        Raw BM25 scores have no fixed scale, so "is 14.2 good?" has no answer.
        This does: 0.8 means the chunk holds 80% of the query's idf weight.
        """
        have = set(tokenize(chunk.search_text))
        weight = {t: self.idf(t) for t in set(terms)}
        total = sum(weight.values())
        return sum(w for t, w in weight.items() if t in have) / total if total else 0.0


@lru_cache(maxsize=1)
def all_chunks() -> list[Chunk]:
    return build_chunks()


@lru_cache(maxsize=None)
def bm25_index(company: str | None) -> BM25:
    """One index per company, so idf is measured inside that help center.

    Across all documents "visa" looks rare and valuable; inside the Visa
    pages it is on every page and should count for almost nothing.
    """
    return BM25([c for c in all_chunks() if company is None or c.company == company])


@lru_cache(maxsize=1)
def _dense_matrix() -> np.ndarray:
    """Vectors for all chunks, computed once and then read from disk."""
    texts = [c.search_text for c in all_chunks()]
    key = hashlib.sha256("\0".join([config.EMBED_MODEL, *texts]).encode()).hexdigest()[:16]
    path = config.CACHE_DIR / "embeddings" / f"{key}.npy"
    if path.exists():
        return np.load(path)
    matrix = llm.embed(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix


def dense_search(query: str, company: str | None, k: int) -> list[tuple[Chunk, float]]:
    """Exact cosine search. 5,000 vectors take milliseconds: no vector DB needed."""
    chunks = all_chunks()
    sims = _dense_matrix() @ llm.embed([query])[0]
    if company:
        sims = np.where([c.company == company for c in chunks], sims, -np.inf)
    order = np.argsort(-sims, kind="stable")[:k]
    return [(chunks[i], float(sims[i])) for i in order if np.isfinite(sims[i])]


def fuse(*rankings: list[tuple[Chunk, float]], k: int) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion: each list gives a chunk 1 / (60 + rank) points.

    Only ranks are used, because BM25 scores (0 to 40) and cosines (0 to 1)
    cannot be added directly.
    """
    points: dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, 1):
            points[chunk.chunk_id] += 1 / (RRF_K + rank)
            by_id[chunk.chunk_id] = chunk
    best = sorted(points, key=lambda c: (-points[c], c))[:k]
    return [(by_id[c], points[c]) for c in best]


def to_hits(ranking: list[tuple[Chunk, float]], terms: list[str]) -> list[dict]:
    wanted = set(terms)
    return [
        {
            "id": c.chunk_id,
            "rank": rank,
            "score": round(score, 4),
            "title": f"{c.title} > {c.heading}" if c.heading else c.title,
            "company": DISPLAY[c.company],
            "product_area": c.product_area,
            "source_url": c.source_url,
            "text": c.text,
            "matched_terms": surface_matches(c.search_text, wanted),
        }
        for rank, (c, score) in enumerate(ranking, 1)
    ]


def usable() -> list[str]:
    return list(RETRIEVERS) if llm.available() else ["bm25"]


def retrieve(query: str, company: str | None, retriever: str = "bm25", k: int = 10, subject: str = "") -> dict:
    """Run one retriever. Returns {searched, lists, confidence, similarity}.

    `company` is a lower-case corpus folder name, or None to search all.
    `query` already contains the subject; `subject` says which words were in it.
    """
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}")
    if company is not None and company not in COMPANIES:
        raise ValueError(f"unknown company {company!r}")
    index = bm25_index(company)
    terms = tokenize(query)
    wide = 50 if retriever == "hybrid" else k  # fuse deep lists, show short ones
    found: dict[str, list[tuple[Chunk, float]]] = {}
    if retriever in ("bm25", "hybrid"):
        found["bm25"] = index.search(terms, wide, frozenset(tokenize(subject)))
    if retriever in ("dense", "hybrid"):
        found["dense"] = dense_search(query, company, wide)
    if retriever == "hybrid":
        found["fused"] = fuse(found["bm25"], found["dense"], k=k)
    final = found["fused" if retriever == "hybrid" else retriever]
    return {
        "searched": len(index.chunks),
        "lists": {name: to_hits(r[:k], terms) for name, r in found.items()},
        "confidence": round(max((index.coverage(terms, c) for c, _ in final[:3]), default=0.0), 3),
        "similarity": round(found["dense"][0][1], 3) if found.get("dense") else None,
    }
