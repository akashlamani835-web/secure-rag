"""Second-pass quality filter for generated Enron questions.

1. Rules: the question must name something specific (a capitalised word or a
   number after the first word, not counting "I"), and the answer must not be
   a question itself.
2. Answerability: the model is given ONLY the source email and the question.
   Keep the question only if its answer contains the stored answer.

Caveat (stated in the results): step 2 keeps questions this model CAN answer
from the right email, so end-to-end accuracy mostly measures retrieval.

Usage:  DATABASE_URL=.../enron python scripts/enron_filter.py
        (reads data/enron/facts_raw.jsonl, writes data/enron/facts.jsonl)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from securerag.db import connect  # noqa: E402
from securerag.evalutil import is_correct  # noqa: E402
from securerag.llm import chat  # noqa: E402

SYSTEM = "Answer the question using only the email. Give a short answer."
QUESTION_WORDS = {"what", "who", "when", "where", "why", "how", "which", "do", "does",
                  "did", "is", "are", "can", "could", "should", "would", "will"}


def specific(q: str) -> bool:
    for w in q.split()[1:]:
        w = w.strip("?,.'\"()")
        if w and w != "I" and (w[0].isupper() or any(ch.isdigit() for ch in w)):
            return True
    return False


def answer_is_question(a: str) -> bool:
    return a.rstrip().endswith("?") or a.split()[0].lower() in QUESTION_WORDS


def main(src: Path, dst: Path) -> dict:
    facts = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()]
    stats = {"input": len(facts), "not_specific": 0, "answer_is_question": 0,
             "not_answerable": 0, "llm_error": 0, "kept": 0}
    with connect() as conn, conn.cursor() as cur, open(dst, "w", encoding="utf-8", newline="\n") as fh:
        for f in facts:
            if not specific(f["question"]):
                stats["not_specific"] += 1
                continue
            if answer_is_question(f["answer"]):
                stats["answer_is_question"] += 1
                continue
            cur.execute("SELECT string_agg(text, '\n' ORDER BY ord) FROM chunks WHERE doc_id = %s",
                        (f["doc_id"],))
            email_text = cur.fetchone()[0]
            try:
                got = chat(SYSTEM, f"Email:\n{email_text[:3500]}\n\nQuestion: {f['question']}")["text"]
            except OSError:
                stats["llm_error"] += 1
                continue
            if not is_correct(f["answer"], got):
                stats["not_answerable"] += 1
                continue
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
            stats["kept"] += 1
    return stats


if __name__ == "__main__":
    d = ROOT / "data" / "enron"
    print(json.dumps(main(d / "facts_raw.jsonl", d / "facts.jsonl"), indent=1))
