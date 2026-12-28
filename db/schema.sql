-- Permission-aware RAG schema. Runs once, when the database volume is first created.
CREATE EXTENSION IF NOT EXISTS vector;

-- Who can ask questions.
CREATE TABLE users (
    id   TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE groups (
    id TEXT PRIMARY KEY
);

CREATE TABLE user_groups (
    user_id  TEXT NOT NULL REFERENCES users(id)  ON DELETE CASCADE,
    group_id TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, group_id)
);

-- What can be retrieved.
CREATE TABLE documents (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    source_path TEXT NOT NULL,
    version     INT  NOT NULL DEFAULT 1,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 384 dimensions = bge-small-en / all-MiniLM-L6-v2. Filled on day 2.
CREATE TABLE chunks (
    id        TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord       INT  NOT NULL,
    text      TEXT NOT NULL,
    embedding vector(384),
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX chunks_doc_idx ON chunks(doc_id);
CREATE INDEX chunks_tsv_idx ON chunks USING gin(tsv);
CREATE INDEX chunks_emb_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- Permissions live HERE, not copied onto chunks: revoking = deleting one row,
-- effective on the next query (threat T6 in DESIGN.md).
CREATE TYPE principal_type AS ENUM ('user', 'group', 'public');

CREATE TABLE doc_acl (
    doc_id         TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    principal_type principal_type NOT NULL,
    principal_id   TEXT NOT NULL,          -- '*' for public
    PRIMARY KEY (doc_id, principal_type, principal_id)
);
CREATE INDEX doc_acl_principal_idx ON doc_acl(principal_type, principal_id);

-- Every query is auditable (goal 4).
CREATE TABLE audit_log (
    id                BIGSERIAL PRIMARY KEY,
    ts                TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id           TEXT NOT NULL,
    query             TEXT NOT NULL,
    eligible_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    used_chunk_ids    TEXT[] NOT NULL DEFAULT '{}',
    refused           BOOLEAN NOT NULL DEFAULT false,
    latency_ms        INT,
    tokens            INT
);
