"""Read every document listed in the database, chunk it, embed the chunks and
store them. Idempotent: a document's old chunks are replaced.

A chunk whose exact text is already stored keeps its stored vector (same text,
same model, same vector), so re-ingesting after a small change only embeds
what changed.

Usage:  python scripts/ingest.py [--org data/org] [--max-words 200] [--overlap 40]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgvector.psycopg import register_vector  # noqa: E402

from securerag.chunking import chunk_text  # noqa: E402
from securerag.db import connect  # noqa: E402
from securerag.embed import MAX_TOKENS, count_tokens, embed_passages  # noqa: E402
from securerag.injection import detect  # noqa: E402
from securerag.migrate import migrate  # noqa: E402

SUPPORTED = {".md", ".txt"}


def read_document(path: Path) -> str:
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"unsupported file type: {path.name}")
    return path.read_text(encoding="utf-8")


def ingest(org: Path, max_words: int = 200, overlap: int = 40) -> dict:
    t0 = time.perf_counter()
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT id, source_path FROM documents ORDER BY id")
            docs = cur.fetchall()
            rows = []   # (chunk_id, doc_id, ord, text)
            for doc_id, rel in docs:
                text = read_document(org / rel)
                for i, c in enumerate(chunk_text(text, max_words, overlap,
                                                 count_tokens=count_tokens, max_tokens=MAX_TOKENS)):
                    rows.append((f"{doc_id}#{i}", doc_id, i, c))
            cur.execute("SELECT DISTINCT ON (text) text, embedding FROM chunks")
            known = dict(cur.fetchall())
            todo = sorted({r[3] for r in rows} - known.keys())
            if todo:
                known.update(zip(todo, embed_passages(todo)))
            vectors = [known[r[3]] for r in rows]
            cur.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", ([d for d, _ in docs],))
            cur.executemany(
                "INSERT INTO chunks(id, doc_id, ord, text, embedding, flagged, flag_reasons) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [(*r, v, bool(detect(r[3])), detect(r[3])) for r, v in zip(rows, vectors)])
    return {"documents": len(docs), "chunks": len(rows), "embedded": len(todo),
            "flagged": sum(bool(detect(r[3])) for r in rows),
            "seconds": round(time.perf_counter() - t0, 1)}


def reflag() -> dict:
    """Recompute injection flags for every stored chunk (fast: no embedding)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT id, text FROM chunks")
        rows = [(cid, detect(t)) for cid, t in cur.fetchall()]
        cur.executemany("UPDATE chunks SET flagged = %s, flag_reasons = %s WHERE id = %s",
                        [(bool(r), r, cid) for cid, r in rows])
    return {"chunks": len(rows), "flagged": sum(bool(r) for _, r in rows)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="data/org")
    ap.add_argument("--max-words", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--reflag-only", action="store_true",
                    help="re-run injection detection on stored chunks, without re-embedding")
    a = ap.parse_args()
    migrate()   # here, not inside ingest(): a migration needs exclusive table locks
    if a.reflag_only:
        print(reflag())
        raise SystemExit
    print(ingest(Path(a.org), a.max_words, a.overlap))
