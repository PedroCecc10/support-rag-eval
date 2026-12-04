"""Scoring a ranked list against the labelled relevant documents of a question."""
import time


def hit_at(ranked, relevant, k):
    """1 if any relevant document is in the top k, else 0."""
    return float(any(d in relevant for d in ranked[:k]))


def recall_at(ranked, relevant, k):
    """Share of the relevant documents that made the top k."""
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked, relevant, k=10):
    """1 / rank of the first relevant document, 0 if none in the top k."""
    for rank, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


COLUMNS = ["hit@1", "hit@3", "hit@5", "recall@5", "MRR@10"]


def score_one(ranked, relevant):
    return {
        "hit@1": hit_at(ranked, relevant, 1),
        "hit@3": hit_at(ranked, relevant, 3),
        "hit@5": hit_at(ranked, relevant, 5),
        "recall@5": recall_at(ranked, relevant, 5),
        "MRR@10": reciprocal_rank(ranked, relevant, 10),
    }


def evaluate(retriever, questions, methods):
    """Run every method on every question. Returns (summary, per_question)."""
    summary, per_question = {}, {}
    for m in methods:
        search = getattr(retriever, m)
        rows, elapsed = [], 0.0
        for q in questions:
            start = time.perf_counter()
            ranked = search(q["text"], 10)
            elapsed += time.perf_counter() - start
            row = score_one(ranked, set(q["relevant"]))
            row["first_rank"] = next((i for i, d in enumerate(ranked, 1) if d in q["relevant"]), None)
            rows.append(row)
        per_question[m] = rows
        summary[m] = {c: sum(r[c] for r in rows) / len(rows) for c in COLUMNS}
        summary[m]["ms"] = 1000 * elapsed / len(questions)
    return summary, per_question


def format_table(summary):
    header = "| method | " + " | ".join(COLUMNS) + " | ms/query |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 2)]
    for m, row in summary.items():
        cells = " | ".join(f"{row[c]:.2f}" for c in COLUMNS)
        lines.append(f"| {m} | {cells} | {row['ms']:.2f} |")
    return "\n".join(lines)
