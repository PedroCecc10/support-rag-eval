"""Embeddings.

Offline (default): HashEmbedder, a deterministic hashed TF-IDF vector over words and character 4-grams.
It is not a language model. The 4-grams give it some tolerance for spelling and word forms, which plain
keyword search does not have, so it behaves differently enough from BM25 to make fusion worth testing.

Production: set RAG_EMBED_URL (and RAG_EMBED_KEY, RAG_EMBED_MODEL, RAG_EMBED_DIM) to call a hosted
embedding endpoint that accepts {"model": ..., "input": [texts]} and returns {"data": [{"embedding": [...]}]}.
"""
import hashlib
import json
import math
import os
import urllib.request
from collections import Counter

from .text import words


def _bucket(feature, dim):
    digest = hashlib.md5(feature.encode()).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


def _normalise(vec):
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class HashEmbedder:
    name = "hash-tfidf"

    def __init__(self, dim=256, ngram_weight=0.5):
        self.dim = dim
        self.ngram_weight = ngram_weight
        self.idf = {}
        self.n_docs = 0

    def features(self, text):
        feats = []
        for w in words(text):
            feats.append(("w:" + w, 1.0))
            padded = f"<{w}>"
            feats += [("g:" + padded[i:i + 4], self.ngram_weight) for i in range(len(padded) - 3)]
        return feats

    def fit(self, texts):
        """Learn document frequencies from the corpus (needed for the IDF part)."""
        df = Counter()
        for t in texts:
            df.update({f for f, _ in self.features(t)})
        self.n_docs = len(texts)
        self.idf = {f: math.log((1 + self.n_docs) / (1 + c)) + 1 for f, c in df.items()}
        return self

    def embed(self, texts, query=False):
        unseen = math.log(1 + self.n_docs) + 1
        out = []
        for t in texts:
            counts, weight = Counter(), {}
            for f, w in self.features(t):
                counts[f] += 1
                weight[f] = w
            vec = [0.0] * self.dim
            for f, c in counts.items():
                i, sign = _bucket(f, self.dim)
                vec[i] += sign * (1 + math.log(c)) * self.idf.get(f, unseen) * weight[f]
            out.append(_normalise(vec))
        return out

    def state(self):
        return {"dim": self.dim, "ngram_weight": self.ngram_weight, "n_docs": self.n_docs, "idf": self.idf}

    @classmethod
    def from_state(cls, state):
        e = cls(state["dim"], state["ngram_weight"])
        e.n_docs, e.idf = state["n_docs"], state["idf"]
        return e


class HostedEmbedder:
    """Calls a hosted embedding endpoint. Used only when RAG_EMBED_URL is set."""

    name = "hosted"

    def __init__(self, url, key, model, dim, query_prefix=""):
        self.url, self.key, self.model, self.dim = url, key, model, dim
        self.query_prefix = query_prefix

    def fit(self, texts):
        return self

    def embed(self, texts, query=False, batch=64):
        out = []
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            if query:
                chunk = [self.query_prefix + t for t in chunk]
            body = json.dumps({"model": self.model, "input": chunk}).encode()
            req = urllib.request.Request(self.url, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}",
            })
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)["data"]
            out += [_normalise(item["embedding"]) for item in data]
        return out

    def state(self):
        return {"model": self.model, "dim": self.dim}


def get_embedder():
    url = os.environ.get("RAG_EMBED_URL")
    if url:
        return HostedEmbedder(
            url=url,
            key=os.environ.get("RAG_EMBED_KEY", ""),
            model=os.environ.get("RAG_EMBED_MODEL", ""),
            dim=int(os.environ.get("RAG_EMBED_DIM", "768")),
            query_prefix=os.environ.get("RAG_EMBED_QUERY_PREFIX", ""),
        )
    return HashEmbedder(dim=int(os.environ.get("RAG_EMBED_DIM", "256")))
