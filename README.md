# support-rag-eval

Retrieval for a student-support desk, with a test that measures it. A new student message is matched against two kinds of documents, policy pages and solved past cases, using keyword search, vector search, or both merged with reciprocal rank fusion. An evaluation harness runs every variant on a labelled question set and prints hit@k and MRR side by side, so a change to the search is judged by numbers instead of by a few hand-picked examples.

This is a generic version of a system I built and run in production. Names and data are invented.

## How it works

```mermaid
flowchart TD
    A[data/docs.json<br>policy pages + past cases] --> B[build_index]
    B --> C[BM25 keyword index]
    B --> D[Embeddings<br>hashed TF-IDF offline, hosted model in production]
    D --> E[Vector store<br>SQLite offline, Postgres + pgvector in production]
    Q[Student question] --> C
    Q --> E
    C --> F[Keyword top 20]
    E --> G[Vector top 20]
    F --> H[Reciprocal rank fusion]
    G --> H
    H --> I[Optional re-ranker]
    I --> J[Ranked documents]
    J --> K[Evaluation<br>hit@k and MRR against data/questions.json]
    K --> L[Comparison table]
```

The variants that get compared:

| Method | What it does |
|---|---|
| `keyword` | BM25 over title and body |
| `vector` | Cosine similarity between the question and document embeddings |
| `hybrid` | Reciprocal rank fusion (k = 60) of the keyword and vector top 20 |
| `hybrid_rerank` | The hybrid top 20, re-ordered by a second-stage scorer that reads the question and each document together |
| `hybrid_solved` | Hybrid, but past cases that never got a solution are left out of the index |

The last variant is there because past cases are uneven. A case that was closed without an answer looks very similar to the next question about the same problem, so it takes a top slot and gives support nothing to use. Leaving those cases out can help, but you lose the question that only an unsolved case matches (q15 below).

## Run it

Needs Python 3.9 or later. No packages, no network, no API key.

```bash
python3 run.py                       # build the index, run every method, print the table
python3 run.py --details             # also show the rank of the first relevant doc per question
python3 run.py search "my card was declined"
python3 -m unittest discover -s tests
```

The index is written to `index.sqlite` (ignored by git) and rebuilt on every run.

### Production path

The same code runs against Postgres and a hosted embedding model when these are set:

| Variable | Effect |
|---|---|
| `RAG_DATABASE_URL` | Use Postgres with pgvector instead of SQLite. The table and HNSW index come from `sql/schema.sql`. Install `requirements-prod.txt` first. |
| `RAG_EMBED_URL` | Call a hosted embedding endpoint (`{"model", "input"}` in, `{"data": [{"embedding"}]}` out) instead of the hashed TF-IDF embedder |
| `RAG_EMBED_KEY`, `RAG_EMBED_MODEL`, `RAG_EMBED_DIM` | Credentials, model name and vector size for that endpoint |
| `RAG_EMBED_QUERY_PREFIX` | Text put in front of questions, for models trained with a query instruction |

The re-ranker in this repo is a small lexical scorer so the demo stays offline. In production that slot holds a cross-encoder model.

## Sample results

From `python3 run.py` on the invented corpus: 20 documents (10 policy pages, 10 past cases, 8 of them solved) and 15 questions, each labelled with the documents that answer it.

| method | hit@1 | hit@3 | hit@5 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| keyword | 0.73 | 0.93 | 0.93 | 0.80 | 0.82 | 0.03 |
| vector | 0.53 | 0.80 | 0.87 | 0.73 | 0.69 | 0.35 |
| hybrid | 0.67 | 0.93 | 1.00 | 0.87 | 0.79 | 0.36 |
| hybrid_rerank | 0.73 | 0.93 | 1.00 | 0.87 | 0.83 | 0.93 |
| hybrid_solved | 0.60 | 0.93 | 0.93 | 0.80 | 0.73 | 0.33 |

How to read it:

- **hit@k** is the share of questions with at least one relevant document in the top k.
- **recall@5** is the share of all relevant documents that made the top 5.
- **MRR@10** is the average of 1 / rank of the first relevant document (0 if it is not in the top 10).
- Hybrid is the only first-stage method that puts something useful in the top 5 for every question. Keyword misses one question that shares no words with its answer ("erase everything you store about me"); vector misses two that keyword gets. Fusion also costs a little at rank 1: hybrid has a lower hit@1 than keyword alone.
- The re-ranker moves the right document up to first place more often, at two to three times the cost per question.
- With 15 questions, one question is 0.07 on every hit@k column. Treat small gaps as noise.

The hashed TF-IDF embedder is not a language model. It knows nothing about synonyms, so these numbers say little about how a real embedding model would compare. What carries over is the method: a fixed question set, labels, and the same metrics for every variant.

## How the code is laid out

```text
run.py                    build the index, evaluate, print the table; `search` for one question
supportrag/text.py        tokenising, stop words, a small stemmer
supportrag/bm25.py        keyword search
supportrag/embed.py       hashed TF-IDF embedder and the hosted-embedding hook
supportrag/store.py       SQLite store (offline) and Postgres + pgvector store (production)
supportrag/retrieve.py    index building, reciprocal rank fusion, re-ranker, the five methods
supportrag/metrics.py     hit@k, recall@k, MRR and the comparison table
sql/schema.sql            pgvector table and HNSW index
data/docs.json            invented policy pages and past cases
data/questions.json       invented questions with their relevant documents
tests/test_retrieval.py   metric maths, embedder, end-to-end checks
```

## Limits

- Labels list the documents that answer each question. Documents that are related but not listed count as misses.
- The Postgres path has the same interface as the SQLite one but is not exercised by the tests.
- Vector search always returns k documents, even when nothing in the corpus fits the question. A score threshold or a "no good match" check belongs in front of any answer that is built from the results.

## License

MIT. See [LICENSE](LICENSE).
