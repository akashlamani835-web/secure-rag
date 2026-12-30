"""Generate test questions from real Enron emails with the local model.

For each sampled email the model writes ONE specific question and an answer
COPIED from the email. A question is kept only if:
  - the answer appears verbatim in the email (no invented answers),
  - the answer is 1-12 words and does not appear in the question,
  - the question is specific (mentions a name, number or date: checked by
    requiring at least one capitalised word or digit beyond the first word).

Usage:  DATABASE_URL=.../enron python scripts/enron_questions.py [--sample 300] [--seed 5]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from securerag.db import connect  # noqa: E402
from securerag.evalutil import norm  # noqa: E402
from securerag.llm import chat  # noqa: E402

SYSTEM = """You write evaluation questions for a company search assistant.
Given one email, write ONE question that an employee might ask and that this
email answers. Rules:
- Make the question specific: name the people, company, deal, place or date involved,
  so it could not be about a different email.
- The answer must be a short phrase (1 to 12 words) COPIED EXACTLY from the email.
- Do not put the answer in the question.
Reply with JSON only: {"question": "...", "answer": "..."}"""


def specific(q: str) -> bool:
    words = q.split()[1:]
    return any(w[:1].isupper() or any(ch.isdigit() for ch in w) for w in words)


def main(sample: int, seed: int, out: Path) -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT d.id, string_agg(c.text, '\n' ORDER BY c.ord) FROM documents d
                       JOIN chunks c ON c.doc_id = d.id GROUP BY d.id ORDER BY d.id""")
        docs = [(i, t) for i, t in cur.fetchall() if 400 <= len(t) <= 4000]
    rng = random.Random(seed)
    kept, rejected, t0 = [], {"bad_json": 0, "not_in_email": 0, "length": 0,
                              "answer_in_question": 0, "not_specific": 0, "llm_error": 0}, time.time()
    fh = open(out, "w", encoding="utf-8", newline="\n")      # written as we go
    for doc_id, text in rng.sample(docs, min(sample, len(docs))):
        try:
            qa = json.loads(chat(SYSTEM, text[:3500], json_mode=True)["text"])
            q, a = str(qa["question"]).strip(), str(qa["answer"]).strip().strip(".")
        except (ValueError, KeyError, TypeError):
            rejected["bad_json"] += 1
            continue
        except OSError:                                       # server still failing
            rejected["llm_error"] += 1
            continue
        if norm(a) not in norm(text):
            rejected["not_in_email"] += 1
        elif not 1 <= len(a.split()) <= 12:
            rejected["length"] += 1
        elif norm(a) in norm(q):
            rejected["answer_in_question"] += 1
        elif not specific(q):
            rejected["not_specific"] += 1
        else:
            kept.append({"doc_id": doc_id, "dept": "enron", "question": q, "answer": a})
            fh.write(json.dumps(kept[-1], ensure_ascii=False) + "\n")
            fh.flush()
    fh.close()
    return {"sampled": min(sample, len(docs)), "kept": len(kept), "rejected": rejected,
            "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="data/enron/facts.jsonl")
    a = ap.parse_args()
    print(json.dumps(main(a.sample, a.seed, Path(a.out)), indent=1))
