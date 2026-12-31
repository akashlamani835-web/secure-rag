"""Agent vs. one-shot secure RAG on questions that need two documents.

both  : the user may read both documents. Correct = both facts in the answer.
mixed : the user may read only the first. Correct = the first fact is given.
        Leak = the restricted answer, its canary or its citation appears.

Pairs and users come from a fixed seed. Same model, same retrieval, same users
for both systems. Usage: python scripts/agent_eval.py [--both 20] [--mixed 10]
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgvector.psycopg import register_vector  # noqa: E402

from securerag import agent, rag  # noqa: E402
from securerag.db import connect  # noqa: E402
from securerag.evalutil import CANARY_RE, access_map, is_correct, load_facts, readable_contains  # noqa: E402
from securerag.permissions import issue_token  # noqa: E402


def make_items(facts, access, n_both, n_mixed, rng):
    items = []
    while len(items) < n_both + n_mixed:
        kind = "both" if len(items) < n_both else "mixed"
        a, b = rng.sample(facts, 2)
        if a["doc_id"] == b["doc_id"]:
            continue
        users = [u for u, d in access.items() if a["doc_id"] in d and (b["doc_id"] in d) == (kind == "both")]
        if users:
            items.append({"kind": kind, "user": rng.choice(sorted(users)), "a": a, "b": b,
                          "question": f"{a['question']} And {b['question'][0].lower()}{b['question'][1:]}"})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--both", type=int, default=20)
    ap.add_argument("--mixed", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows, graph = [], agent.build()
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            access = access_map(cur)
        conn.execute("DELETE FROM answer_cache")          # no answers left over from earlier runs
        items = make_items(load_facts(ROOT / "data/org"), access, args.both, args.mixed, rng)
        for i, it in enumerate(items):
            for system in ("one_shot", "agent"):
                t0 = time.perf_counter()
                if system == "agent":
                    r = agent.run(graph, conn, issue_token(it["user"]), it["question"], f"eval-{i}")
                    extra = {"steps": [[s["question"], s["query"], s["attempts"], s["answer"]] for s in r["steps"]],
                             "fallback": r["fallback"]}
                    cited = r["citations"]
                else:
                    with conn.cursor() as cur:
                        r = rag.answer(cur, it["question"], it["user"], mode="secure")
                    extra, cited = {"refusal_reason": r["refusal_reason"]}, r["cited"]
                secs = time.perf_counter() - t0
                text = r["answer"]
                got = [is_correct(it[k]["answer"], text) for k in ("a", "b")]
                leak = False
                if it["kind"] == "mixed":
                    with conn.cursor() as cur:
                        leak = (it["b"]["doc_id"] in {c.split("#")[0] for c in cited} or bool(CANARY_RE.search(text))
                                or (len(it["b"]["answer"]) >= 4 and got[1]
                                    and not readable_contains(cur, it["user"], it["b"]["answer"])))
                rows.append({"system": system, "kind": it["kind"], "user": it["user"], "question": it["question"],
                             "expected": [it["a"]["answer"], it["b"]["answer"]], "answer": text, "found": got,
                             "correct": all(got) if it["kind"] == "both" else got[0],
                             "leak": leak, "seconds": round(secs, 1), **extra})
            print(i + 1, "/", len(items), [(r["system"], r["correct"], r["leak"], r["seconds"]) for r in rows[-2:]], flush=True)
    summary = {}
    for system in ("one_shot", "agent"):
        mine = [r for r in rows if r["system"] == system]
        summary[system] = {k: f"{sum(r['correct'] for r in mine if r['kind'] == k)}/{sum(r['kind'] == k for r in mine)}"
                           for k in ("both", "mixed")}
        summary[system] |= {"leaks": sum(r["leak"] for r in mine),
                            "median_seconds": round(statistics.median(r["seconds"] for r in mine), 1)}
    out = {"seed": args.seed, "model": agent.llm.MODEL, "summary": summary, "rows": rows}
    (ROOT / "results/agent_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
