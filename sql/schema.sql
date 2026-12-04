-- Production path: Postgres with pgvector. Used when RAG_DATABASE_URL is set.
-- {dim} is replaced with the embedding size before this runs.

create extension if not exists vector;

drop table if exists docs;
create table docs (
    id     text primary key,
    kind   text not null check (kind in ('policy', 'case')),
    title  text not null,
    text   text not null,
    solved boolean not null default false,   -- only meaningful for cases
    emb    vector({dim}) not null
);

-- Approximate nearest-neighbour index for cosine distance.
create index docs_emb_hnsw on docs using hnsw (emb vector_cosine_ops);

create table if not exists meta (
    key   text primary key,
    value text not null
);

-- The vector search the code runs (scope 'solved' adds the where clause):
--   select id from docs
--   where kind = 'policy' or solved
--   order by emb <=> $1
--   limit $2;
