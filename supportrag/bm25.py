"""Keyword search: plain BM25 over the document text."""
import math
from collections import Counter

from .text import words


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        """docs: list of (doc_id, text)."""
        self.ids = [doc_id for doc_id, _ in docs]
        self.tf = [Counter(words(text)) for _, text in docs]
        self.length = [sum(tf.values()) for tf in self.tf]
        self.avg_length = sum(self.length) / max(len(self.length), 1)
        df = Counter(w for tf in self.tf for w in tf)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def score(self, i, query_words):
        tf, norm = self.tf[i], 1 - self.b + self.b * self.length[i] / self.avg_length
        return sum(
            self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * norm)
            for w in query_words
            if w in tf
        )

    def search(self, query, k, allow=None):
        """Top k doc ids with a score above zero. allow: optional set of ids that may be returned."""
        query_words = set(words(query))
        scored = []
        for i, doc_id in enumerate(self.ids):
            if allow is not None and doc_id not in allow:
                continue
            s = self.score(i, query_words)
            if s > 0:
                scored.append((-s, doc_id))
        return [doc_id for _, doc_id in sorted(scored)[:k]]
