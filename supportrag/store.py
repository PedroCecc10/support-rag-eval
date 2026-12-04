"""Where documents and their vectors live.

Offline (default): SqliteStore. Vectors are stored as float32 blobs and searched by brute force,
which is fine for a few thousand documents.

Production: set RAG_DATABASE_URL to a Postgres database with the pgvector extension. PgStore creates
the table from sql/schema.sql and searches with the HNSW index (needs `pip install -r requirements-prod.txt`).
"""
import array
import json
import os
import pathlib
import sqlite3

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Which documents a search may return.
SCOPES = {"all": None, "solved": "kind = 'policy' or solved"}


def in_scope(doc, scope):
    return scope == "all" or doc["kind"] == "policy" or bool(doc.get("solved"))


class SqliteStore:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("create table if not exists meta (key text primary key, value text not null)")

    def write(self, docs, vectors):
        self.db.execute("drop table if exists docs")
        self.db.execute(
            "create table docs (id text primary key, kind text, title text, text text, solved integer, emb blob)"
        )
        self.db.executemany(
            "insert into docs values (?, ?, ?, ?, ?, ?)",
            [(d["id"], d["kind"], d["title"], d["text"], int(bool(d.get("solved"))),
              array.array("f", v).tobytes()) for d, v in zip(docs, vectors)],
        )
        self.db.commit()
        self._vectors = None

    def all_docs(self):
        rows = self.db.execute("select id, kind, title, text, solved from docs order by id").fetchall()
        return [{"id": r[0], "kind": r[1], "title": r[2], "text": r[3], "solved": bool(r[4])} for r in rows]

    def vector_search(self, qvec, k, scope="all"):
        if getattr(self, "_vectors", None) is None:
            rows = self.db.execute("select id, kind, solved, emb from docs").fetchall()
            self._vectors = [({"id": r[0], "kind": r[1], "solved": bool(r[2])}, array.array("f", r[3]))
                             for r in rows]
        scored = [(-sum(a * b for a, b in zip(qvec, vec)), doc["id"])
                  for doc, vec in self._vectors if in_scope(doc, scope)]
        return [doc_id for _, doc_id in sorted(scored)[:k]]

    def set_meta(self, key, value):
        self.db.execute("insert or replace into meta values (?, ?)", (key, json.dumps(value)))
        self.db.commit()

    def get_meta(self, key):
        row = self.db.execute("select value from meta where key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None


class PgStore:
    def __init__(self, url):
        import psycopg
        from pgvector.psycopg import register_vector

        self.db = psycopg.connect(url, autocommit=True)
        self.db.execute("create extension if not exists vector")
        register_vector(self.db)

    def write(self, docs, vectors):
        sql = (ROOT / "sql" / "schema.sql").read_text().replace("{dim}", str(len(vectors[0])))
        self.db.execute(sql)
        with self.db.cursor() as cur:
            cur.executemany(
                "insert into docs (id, kind, title, text, solved, emb) values (%s, %s, %s, %s, %s, %s::vector)",
                [(d["id"], d["kind"], d["title"], d["text"], bool(d.get("solved")), str(list(v)))
                 for d, v in zip(docs, vectors)],
            )

    def all_docs(self):
        rows = self.db.execute("select id, kind, title, text, solved from docs order by id").fetchall()
        return [{"id": r[0], "kind": r[1], "title": r[2], "text": r[3], "solved": r[4]} for r in rows]

    def vector_search(self, qvec, k, scope="all"):
        where = f"where {SCOPES[scope]}" if SCOPES[scope] else ""
        rows = self.db.execute(
            f"select id from docs {where} order by emb <=> %s::vector limit %s", (str(list(qvec)), k)
        ).fetchall()
        return [r[0] for r in rows]

    def set_meta(self, key, value):
        self.db.execute(
            "insert into meta values (%s, %s) on conflict (key) do update set value = excluded.value",
            (key, json.dumps(value)),
        )

    def get_meta(self, key):
        row = self.db.execute("select value from meta where key = %s", (key,)).fetchone()
        return json.loads(row[0]) if row else None


def open_store(sqlite_path=None):
    url = os.environ.get("RAG_DATABASE_URL")
    if url:
        return PgStore(url)
    return SqliteStore(sqlite_path or os.environ.get("RAG_SQLITE_PATH", ROOT / "index.sqlite"))
