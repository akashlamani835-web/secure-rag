"""Day 8 final evaluation, run unattended (survives the chat session ending).

1. Re-ingest Enron (chunks carry the capped email header block and fit the
   embedding model's 512-token limit), then re-measure retrieval recall@k.
2. Tune k (passages given to the model) on the DEV split: k=5 vs k=3.
3. Pick k by DEV lenient accuracy only (tie -> 5). The test split is never
   looked at while choosing.
4. Final numbers on the TEST split: naive vs secure, accuracy and leaks.
5. Attack suite, secure mode, with the real model on the synthetic company
   (re-measures the counterfactual existence probe with a real model).

Every step's output is appended to logs/final_pipeline.log, and a step whose
results file already exists is skipped, so the script can simply be re-run
after an interruption.

Usage:  python scripts/final_pipeline.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = ROOT / "logs" / "final_pipeline.log"
ENV = dict(os.environ, DATABASE_URL="postgresql://securerag:securerag_local_dev@localhost:5433/enron",
           PYTHONWARNINGS="ignore")
RES = ROOT / "results"
MARK = ROOT / "logs" / "enron_reingested_token_capped"
ORG_DB = "postgresql://securerag:securerag_local_dev@localhost:5433/securerag"


def log(msg: str):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


def run(args: list[str], env: dict = ENV, tries: int = 2):
    for attempt in range(1, tries + 1):
        log("RUN " + " ".join(args) + f"   [db: {env['DATABASE_URL'].rsplit('/', 1)[1]}]"
            + (f"  (attempt {attempt})" if attempt > 1 else ""))
        p = subprocess.run([PY, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        tail = "\n".join(l for l in p.stdout.splitlines() if l.strip())[-1500:]
        log(f"exit {p.returncode}\n{tail}\n{p.stderr[-800:] if p.returncode else ''}")
        if p.returncode == 0:
            return
        time.sleep(60)                         # e.g. let a crashed database recover
    raise SystemExit(f"step failed: {args}")


def evaluate(mode: str, split: str, k: int, tag: str, leaks: bool):
    out = RES / f"eval_{tag}{mode}.json"
    if out.exists():
        log(f"skip (exists) {out.name}")
        return json.loads(out.read_text(encoding="utf-8"))
    args = ["scripts/eval_rag.py", "--mode", mode, "--n", "1000", "--org", "data/enron",
            "--facts", "facts_all.jsonl", "--split", split, "--k", str(k), "--tag", tag]
    run(args + ([] if leaks else ["--no-leaks"]))
    return json.loads(out.read_text(encoding="utf-8"))


def main():
    log("=== pipeline start")
    if not MARK.exists():
        run(["scripts/ingest.py", "--org", "data/enron"])
        MARK.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        for k in (5, 3):                      # earlier dev results used the old chunks
            (RES / f"eval_enron_dev_k{k}_secure.json").unlink(missing_ok=True)
    retrieval_done = ROOT / "logs" / "enron_retrieval_token_capped_done"
    if not retrieval_done.exists():           # recall@k on the new chunks
        run(["scripts/retrieval_check.py", "--org", "data/enron", "--out", "enron_retrieval.json"])
        retrieval_done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    dev = {k: evaluate("secure", "dev", k, f"enron_dev_k{k}_", leaks=False)["accuracy_close_pct"]
           for k in (5, 3)}
    k = 3 if dev[3] > dev[5] else 5
    log(f"dev lenient accuracy {dev} -> chosen k={k}")
    for mode in ("naive", "secure"):
        evaluate(mode, "test", k, "enron_test_", leaks=True)
    attacks_done = ROOT / "logs" / "attacks_secure_counterfactual_done"
    if not attacks_done.exists():
        run(["scripts/attack_suite.py", "--modes", "secure"], env=dict(ENV, DATABASE_URL=ORG_DB))
        attacks_done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    log("=== pipeline done")


if __name__ == "__main__":
    main()
