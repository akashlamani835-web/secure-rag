"""Checks on stored chunks and embeddings. Needs the database and runs the
real model (downloads it on first use). Skipped if the database is down."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from securerag.db import connect  # noqa: E402

try:
    connect().close()
except Exception:  # pragma: no cover
    pytest.skip("database not running", allow_module_level=True)

from pgvector.psycopg import register_vector  # noqa: E402

import ingest  # noqa: E402
import load_org  # noqa: E402
from securerag.embed import DIM, embed_passages, embed_query  # noqa: E402


@pytest.fixture(scope="module")
def cur():
    load_org.load(ROOT / "data" / "org")
    ingest.ingest(ROOT / "data" / "org")
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as c:
            yield c


def test_every_document_has_chunks(cur):
    cur.execute("SELECT count(*) FROM documents d WHERE NOT EXISTS "
                "(SELECT 1 FROM chunks c WHERE c.doc_id = d.id)")
    assert cur.fetchone()[0] == 0


def test_embeddings_present_and_normalised(cur):
    cur.execute("SELECT embedding FROM chunks")
    vecs = [np.asarray(r[0]) for r in cur.fetchall()]
    assert vecs and all(v.shape == (DIM,) for v in vecs)
    assert all(abs(np.linalg.norm(v) - 1) < 1e-3 for v in vecs)


def test_keyword_index_populated(cur):
    cur.execute("SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', 'budget')")
    assert cur.fetchone()[0] > 0


def test_reingest_is_idempotent(cur):
    cur.execute("SELECT count(*) FROM chunks")
    before = cur.fetchone()[0]
    ingest.ingest(ROOT / "data" / "org")
    cur.execute("SELECT count(*) FROM chunks")
    assert cur.fetchone()[0] == before


def test_vector_search_finds_exact_document(cur):
    cur.execute("SELECT doc_id FROM chunks ORDER BY embedding <=> %s LIMIT 3",
                (embed_query("What was the outcome of workplace complaint HR-9830?"),))
    assert "hr-021" in [r[0] for r in cur.fetchall()]


def test_reused_vectors_equal_fresh_embeddings(cur):
    """Re-ingest reuses stored vectors for unchanged text; that is only safe if a
    stored vector is what the model computes today (fails if the model changed)."""
    cur.execute("SELECT text, embedding FROM chunks ORDER BY id LIMIT 20")
    rows = cur.fetchall()
    fresh = embed_passages([t for t, _ in rows])
    for (_, stored), f in zip(rows, fresh):
        assert float(np.dot(np.asarray(stored), f)) > 0.9999
