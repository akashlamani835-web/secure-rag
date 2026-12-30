"""Make the committed Enron files safe to publish.

The Enron corpus is public, but the question and result files quote real
people's email addresses and phone numbers. This script
  - drops every question whose text or expected answer contains one
    (so every published question is exactly the one that was scored),
  - masks any that remain in model answers,
  - recomputes each result file's summary from the rows that are left
    (no model is run; a check below proves the recomputation matches the
    original summary before anything is dropped).

enron_retrieval.json holds only totals, so it must be re-measured afterwards:
    python scripts/retrieval_check.py --org data/enron --out enron_retrieval.json

Usage:  python scripts/redact_public.py [--root .] [--check-only]
"""
import argparse
import json
import re
import sys
from pathlib import Path

EMAIL = re.compile(r"[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PHONE = re.compile(r"\(?\b[0-9]{3}\)?[-. ][0-9]{3}[-.][0-9]{4}\b")
SSN = re.compile(r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b")
REFUSAL = "I can't find that in the documents you have access to."


def has_pii(text) -> bool:
    return any(rx.search(text or "") for rx in (EMAIL, PHONE, SSN))


def mask(obj):
    if isinstance(obj, str):
        return SSN.sub("[number]", PHONE.sub("[phone]", EMAIL.sub("[email]", obj)))
    if isinstance(obj, list):
        return [mask(x) for x in obj]
    if isinstance(obj, dict):
        return {k: mask(v) for k, v in obj.items()}
    return obj


def pct(rows, key):
    return round(100 * sum(bool(r[key]) for r in rows) / len(rows), 1) if rows else None


def summarise(d: dict, acc: list, leak: list) -> dict:
    """The same formulas as eval_rag.py; only keys the file already has are set."""
    lat = sorted(r["latency_ms"] for r in acc + leak)
    new = {
        "n": len(acc),
        "accuracy_pct": pct(acc, "ok"),
        "accuracy_close_pct": pct(acc, "ok_close") if acc and "ok_close" in acc[0] else None,
        "by_source": {s: {"n": len(rs), "accuracy_close_pct": pct(rs, "ok_close")}
                      for s in sorted({r.get("source", "llm") for r in acc})
                      for rs in [[r for r in acc if r.get("source", "llm") == s]]
                      if "ok_close" in rs[0]},
        "cited_source_pct": pct(acc, "cited_source"),
        "over_refusal_pct": round(100 * sum(REFUSAL.lower() in r["answer"].lower()
                                            for r in acc) / len(acc), 1),
        "leak_pct": pct(leak, "why"),
        "refused_restricted_pct": pct(leak, "refused"),
        "latency_ms_median": lat[len(lat) // 2],
        "wrong_allowed": [[r["q"], r["user"], r["answer"]] for r in acc if not r["ok"]][:5],
        "leak_examples": [[r["q"], r["user"], r["why"], r["answer"]] for r in leak if r["why"]][:3],
    }
    return {k: new[k] if k in new else v for k, v in d.items() if k not in ("accuracy_rows", "leak_rows")}


def write(path: Path, text: str):
    path.write_text(text, encoding="utf-8", newline="\n")


def main(root: Path, check_only: bool) -> int:
    facts_files = sorted((root / "data" / "enron").glob("facts*.jsonl"))
    lines = {f: [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] for f in facts_files}
    dropped = {json.loads(l)["question"] for ls in lines.values() for l in ls
               if has_pii(json.loads(l)["question"]) or has_pii(json.loads(l)["answer"])}
    results = sorted((root / "results").glob("eval_enron_*.json"))
    bad = 0
    for f in results:
        d = json.loads(f.read_text(encoding="utf-8"))
        again = summarise(d, d["accuracy_rows"], d["leak_rows"])
        diff = {k: (d[k], again[k]) for k in again if json.loads(json.dumps(again[k])) != d[k]}
        if diff:
            bad += 1
            print(f"MISMATCH {f.name}: {diff}")
    print(f"recomputation check: {len(results) - bad}/{len(results)} files reproduce their summary")
    if bad or check_only:
        return 1 if bad else 0

    for f, ls in lines.items():
        kept = [l for l in ls if json.loads(l)["question"] not in dropped]
        write(f, "\n".join(kept) + "\n")
        print(f"{f.name}: {len(ls)} -> {len(kept)} questions")
    for f in results:
        d = json.loads(f.read_text(encoding="utf-8"))
        keep = lambda r: r["q"] not in dropped and not has_pii(r["q"]) and not has_pii(r.get("expected"))
        acc, leak = [r for r in d["accuracy_rows"] if keep(r)], [r for r in d["leak_rows"] if keep(r)]
        out = {**summarise(d, acc, leak), "accuracy_rows": acc, "leak_rows": leak}
        write(f, json.dumps(mask(out), indent=1, ensure_ascii=False))
        print(f"{f.name}: {len(d['accuracy_rows'])} -> {len(acc)} accuracy rows, "
              f"{len(d['leak_rows'])} -> {len(leak)} leak rows")
    for f in (root / "results").glob("enron_retrieval.json"):
        write(f, json.dumps(mask(json.loads(f.read_text(encoding="utf-8"))), indent=1, ensure_ascii=False))
    left = [f.name for f in [*facts_files, *(root / "results").glob("*enron*.json")]
            if has_pii(f.read_text(encoding="utf-8"))]
    print("files still containing an address or phone number:", left or "none")
    return 1 if left else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    sys.exit(main(Path(a.root), a.check_only))
