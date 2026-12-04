"""Run with: python3 -m unittest discover -s tests"""
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from supportrag.embed import HashEmbedder  # noqa: E402
from supportrag.metrics import evaluate, hit_at, recall_at, reciprocal_rank  # noqa: E402
from supportrag.retrieve import METHODS, Retriever, build_index, rrf  # noqa: E402
from supportrag.store import SqliteStore  # noqa: E402

DOCS = json.loads((ROOT / "data" / "docs.json").read_text())
QUESTIONS = json.loads((ROOT / "data" / "questions.json").read_text())


class MetricsTest(unittest.TestCase):
    def test_hit_recall_mrr(self):
        ranked = ["a", "b", "c", "d", "e", "f"]
        self.assertEqual(hit_at(ranked, {"c"}, 2), 0.0)
        self.assertEqual(hit_at(ranked, {"c"}, 3), 1.0)
        self.assertEqual(recall_at(ranked, {"b", "z"}, 5), 0.5)
        self.assertEqual(reciprocal_rank(ranked, {"d", "f"}), 0.25)
        self.assertEqual(reciprocal_rank(ranked, {"z"}), 0.0)

    def test_rrf_rewards_agreement(self):
        # "b" is second in both lists, so it beats "a" and "c", which are first in only one.
        self.assertEqual(rrf(["a", "b"], ["c", "b"])[0], "b")


class EmbedderTest(unittest.TestCase):
    def test_deterministic_and_normalised(self):
        e = HashEmbedder(dim=64).fit(["refund window", "payment plan"])
        v1, v2 = e.embed(["refund request"])[0], e.embed(["refund request"])[0]
        self.assertEqual(v1, v2)
        self.assertAlmostEqual(sum(x * x for x in v1), 1.0, places=5)

    def test_word_forms_stay_close(self):
        e = HashEmbedder().fit([d["title"] + " " + d["text"] for d in DOCS])
        a, b, c = e.embed(["monthly instalments", "monthly instalment", "certificate name"])
        dot = lambda x, y: sum(p * q for p, q in zip(x, y))  # noqa: E731
        self.assertGreater(dot(a, b), dot(a, c))


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = SqliteStore(":memory:")
        build_index(cls.store, DOCS, HashEmbedder())
        cls.retriever = Retriever(cls.store)   # reloads the embedder state from the index

    def test_labels_point_at_real_docs(self):
        ids = {d["id"] for d in DOCS}
        for q in QUESTIONS:
            self.assertTrue(q["relevant"])
            self.assertLessEqual(set(q["relevant"]), ids, q["id"])

    def test_solved_scope_leaves_out_unsolved_cases(self):
        unsolved = {d["id"] for d in DOCS if d["kind"] == "case" and not d.get("solved")}
        for q in QUESTIONS:
            self.assertFalse(unsolved & set(self.retriever.hybrid_solved(q["text"], 20)))

    def test_hybrid_finds_something_useful_for_every_question(self):
        summary, _ = evaluate(self.retriever, QUESTIONS, METHODS)
        self.assertEqual(summary["hybrid"]["hit@5"], 1.0)
        self.assertGreaterEqual(summary["hybrid"]["hit@5"], summary["keyword"]["hit@5"])
        self.assertGreaterEqual(summary["hybrid"]["hit@5"], summary["vector"]["hit@5"])


if __name__ == "__main__":
    unittest.main()
