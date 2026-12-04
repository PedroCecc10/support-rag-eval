"""Building the index and the retrieval methods that get compared.

  keyword        BM25 only
  vector         embedding similarity only
  hybrid         reciprocal rank fusion (RRF) of the keyword and vector top 20
  hybrid_rerank  hybrid top 20, re-ordered by a second-stage scorer
  hybrid_solved  hybrid, but cases without a recorded solution are left out of the index
"""
import math
from collections import Counter

from .bm25 import BM25
from .embed import HashEmbedder, get_embedder
from .text import doc_text, words

POOL = 20     # candidates each first-stage method hands on to fusion or re-ranking
RRF_K = 60    # the usual RRF constant: damps the gap between rank 1 and rank 2


def build_index(store, docs, embedder=None):
    embedder = embedder or get_embedder()
    texts = [doc_text(d) for d in docs]
    embedder.fit(texts)
    store.write(docs, embedder.embed(texts))
    store.set_meta("embedder", {"name": embedder.name, **embedder.state()})
    return embedder


def load_embedder(store):
    meta = store.get_meta("embedder")
    if meta and meta.get("name") == HashEmbedder.name:
        return HashEmbedder.from_state(meta)
    return get_embedder()


def rrf(*rankings, k=RRF_K):
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to a document's score."""
    score = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            score[doc_id] += 1 / (k + rank)
    return [doc_id for doc_id, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


def _pairs(ws):
    return set(zip(ws, ws[1:]))


class LexicalReranker:
    """Second-stage scorer that looks at the query and one document together.

    It rewards query words found in the title more than in the body, and adjacent word pairs that
    appear in the same order. In production this is the slot for a cross-encoder model; this
    stand-in keeps the demo offline and deterministic.
    """

    def __init__(self, idf):
        self.idf = idf

    def score(self, query, doc):
        q = words(query)
        title, body = set(words(doc["title"])), words(doc["text"])
        body_set = set(body)
        s = 0.0
        for w in set(q):
            weight = self.idf.get(w, 0.0)
            if w in title:
                s += 1.5 * weight
            elif w in body_set:
                s += weight
        s += 0.5 * len(_pairs(q) & (_pairs(body) | _pairs(words(doc["title"]))))
        return s


class Retriever:
    def __init__(self, store, embedder=None):
        self.store = store
        self.embedder = embedder or load_embedder(store)
        self.docs = {d["id"]: d for d in store.all_docs()}
        self.bm25 = BM25([(d["id"], doc_text(d)) for d in self.docs.values()])
        self.reranker = LexicalReranker(self.bm25.idf)
        self.allow = {
            "all": None,
            "solved": {i for i, d in self.docs.items() if d["kind"] == "policy" or d["solved"]},
        }
        self._last_query = (None, None)

    def _qvec(self, query):
        if self._last_query[0] != query:
            self._last_query = (query, self.embedder.embed([query], query=True)[0])
        return self._last_query[1]

    def keyword(self, query, k=POOL, scope="all"):
        return self.bm25.search(query, k, self.allow[scope])

    def vector(self, query, k=POOL, scope="all"):
        return self.store.vector_search(self._qvec(query), k, scope)

    def hybrid(self, query, k=POOL, scope="all"):
        return rrf(self.keyword(query, POOL, scope), self.vector(query, POOL, scope))[:k]

    def hybrid_rerank(self, query, k=POOL, scope="all"):
        candidates = self.hybrid(query, POOL, scope)
        # Ties keep the fused order, so the re-ranker only moves documents it has a reason to move.
        scored = [(-self.reranker.score(query, self.docs[d]), i, d) for i, d in enumerate(candidates)]
        return [d for _, _, d in sorted(scored)][:k]

    def hybrid_solved(self, query, k=POOL):
        return self.hybrid(query, k, scope="solved")


METHODS = ["keyword", "vector", "hybrid", "hybrid_rerank", "hybrid_solved"]
