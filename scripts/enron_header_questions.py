"""Questions built from email HEADERS, with no language model involved.

  "Who sent the email with the subject "<subject>" on <date>?"  ->  the sender

Because neither the question nor the answer comes from the model, these
questions are free of the bias of a model writing its own test. Only
distinctive subjects are used: unique in the corpus after removing
"Re:"/"Fw:", at least 15 characters, and not a generic subject line.

The answer is the sender's name taken from the address
(jane.doe@example.com -> "janet dietrich").

Then every question (LLM-made and header-made) is assigned to a fixed split,
dev or test, from a hash of the question text. Tune on dev, report on test.

Usage:  python scripts/enron_header_questions.py [--n 150] [--seed 11]
        writes data/enron/facts_all.jsonl (llm + header questions, with split)
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ORG = ROOT / "data" / "enron"
GENERIC = {"meeting", "update", "hello", "hi", "question", "questions", "lunch", "info",
           "information", "fyi", "follow up", "thanks", "thank you", "(no subject)", "test"}


def base_subject(s: str) -> str:
    s = re.sub(r"^\s*((re|fw|fwd)\s*:\s*)+", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def split_of(question: str) -> str:
    return "dev" if int(hashlib.sha1(question.encode()).hexdigest(), 16) % 2 == 0 else "test"


def sender_words(addr: str) -> str:
    local = addr.split("@")[0]
    return " ".join(w for w in re.split(r"[^a-z]+", local.lower()) if len(w) > 1)


def main(n: int, seed: int) -> dict:
    m = yaml.safe_load((ORG / "acl.yaml").read_text(encoding="utf-8"))
    docs = []
    for d in m["documents"]:
        text = (ORG / d["path"]).read_text(encoding="utf-8")
        block = text.split("\n\n")[1]          # header block written by enron_build.py
        head = dict(re.findall(r"^(From|Date): (.+)$", block, flags=re.MULTILINE))
        if "From" in head and "Date" in head:
            docs.append((d["id"], base_subject(d["title"]), head["From"].split(",")[0].strip(), head["Date"]))
    counts = Counter(s.lower() for _, s, _, _ in docs)
    good = [x for x in docs if counts[x[1].lower()] == 1 and len(x[1]) >= 15
            and x[1].lower() not in GENERIC and sender_words(x[2])]
    rng = random.Random(seed)
    header = []
    for doc_id, subject, sender, date in rng.sample(good, min(n, len(good))):
        when = datetime.fromisoformat(date).strftime("%B %d, %Y").replace(" 0", " ")
        header.append({"doc_id": doc_id, "dept": "enron", "source": "header",
                       "question": f'Who sent the email with the subject "{subject}" on {when}?',
                       "answer": sender_words(sender)})
    llm = [dict(json.loads(l), source="llm") for l in (ORG / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    allq = [dict(f, split=split_of(f["question"])) for f in llm + header]
    with open(ORG / "facts_all.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for f in allq:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    c = Counter((f["source"], f["split"]) for f in allq)
    return {"distinctive_subjects": len(good), "header_questions": len(header),
            "llm_questions": len(llm), "by_source_split": {f"{a}/{b}": v for (a, b), v in sorted(c.items())}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    print(json.dumps(main(a.n, a.seed), indent=1))
