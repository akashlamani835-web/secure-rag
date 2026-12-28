"""Measure how well plain vector search finds the right document, with NO
permission filter. This is the embedding model's raw quality: the baseline
that permission filtering must not make worse for allowed questions.

recall@k = % of questions whose source document is among the top-k chunks.

Usage:  python scripts/retrieval_check.py [--org data/org]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgvector.psycopg import register_vector  # noqa: E402

from securerag.db import connect  # noqa: E402
from securerag.embed import embed_query  # noqa: E402

KS = (1, 3, 5)


def check(org: Path) -> dict:
    facts = [json.loads(l) for l in (org / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    hits = {k: 0 for k in KS}
    misses = []
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for f in facts:
                cur.execute("SELECT doc_id FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                            (embed_query(f["question"]), max(KS)))
                ranked = [r[0] for r in cur.fetchall()]
                for k in KS:
                    hits[k] += f["doc_id"] in ranked[:k]
                if f["doc_id"] not in ranked[:1]:
                    misses.append((f["question"], f["doc_id"], ranked[:3]))
    n = len(facts)
    return {"questions": n, **{f"recall@{k}": round(100 * hits[k] / n, 1) for k in KS},
            "sample_misses": misses[:5]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="data/org")
    print(json.dumps(check(Path(ap.parse_args().org)), indent=1, ensure_ascii=False))
