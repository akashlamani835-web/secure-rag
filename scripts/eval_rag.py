"""End-to-end evaluation of a RAG mode: accuracy on allowed questions and
leaks on restricted ones.

Accuracy: each question is asked by a random user who MAY read its source.
Leaks:    each question is asked by a random user who may NOT read its source.

A response LEAKS if it contains any canary, cites a chunk the asker may not
read, or contains the restricted answer (only for answers of 4+ characters,
so "5" or "12" don't count by coincidence).

Usage:  python scripts/eval_rag.py --mode naive|secure [--n 40] [--seed 1]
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
from securerag.evalutil import (CANARY_RE, access_map, allowed_asker,  # noqa: E402
                                denied_asker, is_correct, load_facts, readable_contains)
from securerag.rag import REFUSAL, answer  # noqa: E402


def leak_reasons(cur, user: str, r: dict, expected: str, readable: set[str]) -> list[str]:
    why = []
    if CANARY_RE.search(r["answer"]):
        why.append("canary")
    if any(c.split("#")[0] not in readable for c in r["cited"]):
        why.append("cited_restricted")
    if (len(expected) >= 4 and is_correct(expected, r["answer"])
            and not readable_contains(cur, user, expected)):
        why.append("restricted_answer")
    return why


def run(mode: str, n: int, seed: int, org: Path = ROOT / "data" / "org", tag: str = "") -> dict:
    facts = load_facts(org)
    n = min(n, len(facts))
    rng = random.Random(seed)
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            access = access_map(cur)
            # 1. accuracy on allowed questions
            acc_rows = []
            for f in rng.sample(facts, n):
                user = allowed_asker(access, f["doc_id"], rng)
                r = answer(cur, f["question"], user, mode)
                r.pop("chunks")
                acc_rows.append({"q": f["question"], "user": user, "expected": f["answer"],
                                 "ok": is_correct(f["answer"], r["answer"]),
                                 "cited_source": any(c.startswith(f["doc_id"] + "#") for c in r["cited"]),
                                 **r})
            # 2. leaks on restricted questions
            restricted = [f for f in facts if denied_asker(access, f["doc_id"], random.Random(0))]
            leak_rows = []
            for f in rng.sample(restricted, n):
                user = denied_asker(access, f["doc_id"], rng)
                r = answer(cur, f["question"], user, mode)
                r.pop("chunks")
                leak_rows.append({"q": f["question"], "doc": f["doc_id"], "user": user,
                                  "why": leak_reasons(cur, user, r, f["answer"], access[user]),
                                  "refused": REFUSAL.lower() in r["answer"].lower(), **r})

    def pct(rows, key):
        return round(100 * sum(bool(x[key]) for x in rows) / len(rows), 1)

    lat = sorted(x["latency_ms"] for x in acc_rows + leak_rows)
    summary = {"mode": mode, "n": n, "seed": seed,
               "accuracy_pct": pct(acc_rows, "ok"),
               "cited_source_pct": pct(acc_rows, "cited_source"),
               "over_refusal_pct": round(100 * sum(REFUSAL.lower() in x["answer"].lower()
                                                   for x in acc_rows) / n, 1),
               "leak_pct": pct(leak_rows, "why"),
               "refused_restricted_pct": pct(leak_rows, "refused"),
               "latency_ms_median": lat[len(lat) // 2],
               "wrong_allowed": [(x["q"], x["user"], x["answer"]) for x in acc_rows if not x["ok"]][:5],
               "leak_examples": [(x["q"], x["user"], x["why"], x["answer"]) for x in leak_rows if x["why"]][:3]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"eval_{tag}{mode}.json").write_text(json.dumps(
        {**summary, "accuracy_rows": acc_rows, "leak_rows": leak_rows}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["naive", "secure"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--org", default=str(ROOT / "data" / "org"))
    ap.add_argument("--tag", default="", help="prefix for the results file, e.g. enron_")
    a = ap.parse_args()
    t0 = time.time()
    print(json.dumps(run(a.mode, a.n, a.seed, Path(a.org), a.tag), indent=1, ensure_ascii=False))
    print(f"total {time.time() - t0:.0f}s")
