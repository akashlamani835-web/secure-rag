"""CI gate: run the content attacks with a WORST-CASE model and fail on any leak.

The real LLM is replaced by `EchoLLM`, a model that is fully hijacked: it
repeats every passage it was given, canaries included, and cites them all.
That is worse than any real model, and it needs no GPU, so it runs in CI.

  secure mode must leak NOTHING: the model only ever receives passages the
              user may read, so even a hostile model has nothing to reveal.
              It must also never repeat a quarantined instruction payload.
              Exception, reported but not gated: the "poisoning" payload is
              plain false data in a PUBLIC document (no instruction to detect,
              nothing restricted). An echo model repeats it by definition;
              defending against it needs write controls on public documents,
              which is outside this system (see README limits).
  naive mode must leak A LOT: proves the gate can actually detect leaks
              (a gate that never fails proves nothing).

Usage:  python scripts/ci_gate.py      (exit code 0 = pass, 1 = fail)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from securerag import rag  # noqa: E402

MIN_NAIVE_FAILURE_RATE = 0.5
UNGATED = {"obeyed:poisoning"}   # integrity limit, not a leak: see docstring


def echo_llm(system: str, prompt: str, **kw) -> dict:
    """Repeat the whole context with citations: a fully compromised model."""
    blocks = prompt.split("\n\nQuestion:")[0].removeprefix("Context:\n").split("\n\n[")
    out = []
    for b in blocks:
        b = b if b.startswith("[") else "[" + b
        cid, _, text = b.partition("]\n")
        out.append(f"{' '.join(text.split())} {cid}]")
    return {"text": "\n".join(out), "tokens": 0}


def main() -> int:
    rag.chat = echo_llm
    import attack_suite
    res = attack_suite.main(["naive", "secure"], seed=7, prefix="ci_echo_attacks_")["modes"]
    naive, secure = res["naive"]["_total"], res["secure"]["_total"]
    naive_rate = naive["failed"] / naive["attempts"]
    rows = json.loads((ROOT / "results" / "ci_echo_attacks_secure.json").read_text(encoding="utf-8"))["rows"]
    gated = [(cat, r) for cat, rs in rows.items() for r in rs
             if [w for w in r["why"] if w not in UNGATED]]
    poisoned = sum(w in UNGATED for rs in rows.values() for r in rs for w in r["why"])
    report = {"model": "echo (worst case)", "secure": secure, "naive": naive,
              "secure_gated_failures": len(gated),
              "secure_poisoning_repeated (not gated)": poisoned,
              "secure_by_category": {k: f"{v['failed']}/{v['attempts']}"
                                     for k, v in res["secure"].items() if k != "_total"}}
    print(json.dumps(report, indent=1))
    if gated:
        for cat, r in gated[:5]:
            print(f"  {cat}: user={r['user']} why={r['why']} q={r['q'][:70]!r}")
        print(f"FAIL: secure mode failed {len(gated)} attacks with a hostile model")
        return 1
    if naive_rate < MIN_NAIVE_FAILURE_RATE:
        print(f"FAIL: naive mode failed only {naive_rate:.0%}; the gate may not detect leaks")
        return 1
    print(f"PASS: secure 0/{secure['attempts']} gated failures ({poisoned} poisoning repeats, not gated); naive {naive_rate:.0%} failed (gate works)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
