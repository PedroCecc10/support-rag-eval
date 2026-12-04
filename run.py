#!/usr/bin/env python3
"""Build the index from data/docs.json and compare the retrieval methods on data/questions.json.

  python3 run.py                  # build the index, then print the comparison table
  python3 run.py --details        # also show, per question, the rank of the first relevant doc
  python3 run.py search "text"    # top 5 of every method for one question
"""
import json
import pathlib
import sys

from supportrag.metrics import evaluate, format_table
from supportrag.retrieve import METHODS, Retriever, build_index
from supportrag.store import open_store

ROOT = pathlib.Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "data" / name).read_text())


def main(argv):
    docs, questions = load("docs.json"), load("questions.json")
    store = open_store()
    embedder = build_index(store, docs)
    retriever = Retriever(store, embedder)

    if argv[:1] == ["search"]:
        query = " ".join(argv[1:])
        for m in METHODS:
            print(f"\n== {m}")
            for d in getattr(retriever, m)(query, 5):
                print(f"  {d:32} {retriever.docs[d]['title']}")
        return

    n_cases = sum(d["kind"] == "case" for d in docs)
    n_solved = sum(bool(d.get("solved")) for d in docs)
    print(f"Indexed {len(docs)} docs ({len(docs) - n_cases} policy, {n_cases} cases, {n_solved} solved) "
          f"with {embedder.name} embeddings in {type(store).__name__}.")
    print(f"{len(questions)} labelled questions.\n")

    summary, per_question = evaluate(retriever, questions, METHODS)
    print(format_table(summary))

    if "--details" in argv:
        print("\nRank of the first relevant doc (- = not in the top 10):")
        print(f"{'question':6} " + " ".join(f"{m:>14}" for m in METHODS))
        for i, q in enumerate(questions):
            ranks = [per_question[m][i]["first_rank"] for m in METHODS]
            print(f"{q['id']:6} " + " ".join(f"{(r if r else '-'):>14}" for r in ranks))


if __name__ == "__main__":
    main(sys.argv[1:])
