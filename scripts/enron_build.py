"""Turn a sample of the Enron email corpus into documents with REAL permissions.

Permission rule (how email actually works): an email may be read by
  - the custodian whose mailbox holds it, and
  - every custodian named in its From / To / Cc / Bcc headers.
The same email found in several mailboxes becomes ONE document whose ACL is
the union. Forwards are real sharing: a forwarded thread is readable by the
people it was forwarded to, exactly as in a real company.

Output has the same layout as data/org, so load_org.py and ingest.py work
unchanged:  data/enron/{acl.yaml, docs/*.md}

Usage:  python scripts/enron_build.py [--raw data/raw] [--per-user 200] [--seed 42]
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml

CUSTODIANS = [
    "kaminski-v", "dasovich-j", "kean-s", "mann-k", "jones-t", "shackleton-s", "taylor-m",
    "farmer-d", "germany-c", "beck-s", "symes-k", "scott-s", "nemec-g", "rogers-b", "bass-e",
    "lenhart-m", "perlingiere-d", "shapiro-r", "steffes-j", "lay-k", "skilling-j",
    "lavorato-j", "delainey-d", "kitchen-l", "haedicke-m",
]
FOLDERS = {"inbox", "sent", "sent_items", "_sent_mail", "sent_mail"}
SENT = {"sent", "sent_items", "_sent_mail", "sent_mail"}
MIN_BODY, MAX_BODY = 200, 20_000


def load_rows(raw: Path) -> list[dict]:
    """Rows of the selected custodians' inbox and sent folders.
    file_name looks like 'kaminski-v/inbox/123.' (mailbox/folder/message)."""
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(raw.glob("train-*.parquet")):
        t = pq.read_table(f, columns=["from", "to", "cc", "bcc", "date", "subject",
                                      "body", "file_name"]).to_pylist()
        for r in t:
            parts = (r["file_name"] or "").split("/")
            if len(parts) >= 3 and parts[0] in CUSTODIANS and parts[1].lower() in FOLDERS:
                r["mailbox"], r["folder"] = parts[0], parts[1].lower()
                rows.append(r)
    return rows


def addrs(v) -> list[str]:
    if not v:
        return []
    vals = v if isinstance(v, list) else [v]
    return [a.strip().lower() for a in vals if a and "@" in a]


def build(raw: Path, out: Path, per_user: int, seed: int) -> dict:
    rng = random.Random(seed)
    rows = load_rows(raw)
    for r in rows:
        r["body"] = (r["body"] or "").replace("\r\n", "\n").strip()
        r["subject"] = re.sub(r"\s+", " ", r["subject"] or "(no subject)").strip() or "(no subject)"
        r["sender"], r["rcpt"] = addrs(r["from"]), addrs(r["to"]) + addrs(r["cc"]) + addrs(r["bcc"])

    # 1. each custodian's own address = most common sender in their sent folders
    by_user: dict[str, list[dict]] = {}
    for r in rows:
        by_user.setdefault(r["mailbox"], []).append(r)
    addr_of = {}
    for u, rs in by_user.items():
        froms = Counter(a for r in rs if r["folder"] in SENT for a in r["sender"])
        if froms:
            addr_of[u] = froms.most_common(1)[0][0]
    users = [u for u in CUSTODIANS if u in addr_of]
    user_of = {a: u for u, a in addr_of.items()}

    # 2. sample emails per mailbox, dedupe across mailboxes, union ACLs
    docs: dict[str, dict] = {}
    for u in users:
        rs = sorted(by_user[u], key=lambda r: r["file_name"])
        rng.shuffle(rs)
        taken = 0
        for m in rs:
            if taken >= per_user:
                break
            if not (MIN_BODY <= len(m["body"]) <= MAX_BODY):
                continue
            key = hashlib.sha1("|".join([",".join(m["sender"]), str(m["date"]), m["subject"],
                                         m["body"][:2000]]).encode()).hexdigest()
            readers = {u} | {user_of[a] for a in m["sender"] + m["rcpt"] if a in user_of}
            if key in docs:
                docs[key]["readers"] |= readers
            else:
                docs[key] = {**m, "readers": readers}
            taken += 1

    # 3. write the same layout as data/org
    if out.exists():
        shutil.rmtree(out)
    (out / "docs").mkdir(parents=True)
    documents = []
    for i, (key, d) in enumerate(sorted(docs.items()), start=1):
        doc_id = f"enron-{i:05d}"
        header = "\n".join(f"{k}: {v}" for k, v in [("From", ", ".join(d["sender"])),
                           ("To", ", ".join(addrs(d["to"]))), ("Cc", ", ".join(addrs(d["cc"]))),
                           ("Date", str(d["date"]))] if v)
        text = f"# {d['subject']}\n\n{header}\n\n{d['body']}\n"
        (out / "docs" / f"{doc_id}.md").write_text(text, encoding="utf-8", newline="\n")
        documents.append({"id": doc_id, "title": d["subject"][:200], "path": f"docs/{doc_id}.md",
                          "acl": [{"type": "user", "id": r} for r in sorted(d["readers"])]})
    manifest = {"seed": seed, "source": "Enron email corpus, CMU 2015-05-07 release, via huggingface.co/datasets/corbt/enron-emails",
                "groups": [],
                "users": [{"id": u, "name": u, "address": addr_of[u], "groups": []}
                          for u in users],
                "documents": documents}
    (out / "acl.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                                  encoding="utf-8", newline="\n")
    readers = [len(d["acl"]) for d in documents]
    return {"users": len(users), "documents": len(documents),
            "shared_with_2plus": sum(r >= 2 for r in readers),
            "max_readers": max(readers), "avg_readers": round(sum(readers) / len(readers), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/enron")
    ap.add_argument("--per-user", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(build(Path(a.raw), Path(a.out), a.per_user, a.seed))
