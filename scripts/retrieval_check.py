"""Retrieval quality, no LLM. Each question is asked by a random user who MAY
read its source document. recall@k = % whose source document is in the top k.

Modes:
  naive         vector search over ALL chunks, no permission filter (day 2)
  vector        permission-filtered vector search
  keyword       permission-filtered keyword search
  hybrid        both, fused with reciprocal rank fusion
  hybrid_rerank hybrid, then cross-encoder rerank of the top 20

Usage:  python scripts/retrieval_check.py [--modes naive,vector,...] [--seed 1]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgvector.psycopg import register_vector  # noqa: E402

from securerag.db import connect  # noqa: E402
from securerag.evalutil import access_map, allowed_asker, load_facts  # noqa: E402
from securerag.permissions import resolve  # noqa: E402
from securerag.rag import retrieve_naive  # noqa: E402
from securerag.retrieval import search  # noqa: E402

KS = (1, 3, 5)
ALL_MODES = ["naive", "vector", "keyword", "hybrid", "hybrid_rerank"]


def check(mode: str, seed: int, org: Path = ROOT / "data" / "org") -> dict:
    facts = load_facts(org)
    rng = random.Random(seed)
    hits, misses, t0 = {k: 0 for k in KS}, [], time.perf_counter()
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            access = access_map(cur)
            for f in facts:
                user = allowed_asker(access, f["doc_id"], rng)
                if mode == "naive":
                    rows = retrieve_naive(cur, f["question"], max(KS))
                else:
                    rows = search(cur, resolve(cur, user), f["question"], max(KS), mode)
                ranked = [r["doc_id"] for r in rows]
                assert mode == "naive" or set(ranked) <= access[user], "permission filter broken"
                for k in KS:
                    hits[k] += f["doc_id"] in ranked[:k]
                if f["doc_id"] not in ranked[:1]:
                    misses.append([f["question"], f["doc_id"], ranked[:3]])
    n = len(facts)
    return {"mode": mode, "questions": n,
            **{f"recall@{k}": round(100 * hits[k] / n, 1) for k in KS},
            "ms_per_query": round(1000 * (time.perf_counter() - t0) / n),
            "sample_misses": misses[:3]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--org", default=str(ROOT / "data" / "org"))
    ap.add_argument("--out", default="retrieval.json")
    a = ap.parse_args()
    results = [check(m, a.seed, Path(a.org)) for m in a.modes.split(",")]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / a.out).write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print(f"{r['mode']:14} @1 {r['recall@1']:5}  @3 {r['recall@3']:5}  @5 {r['recall@5']:5}"
              f"  {r['ms_per_query']} ms/query")
