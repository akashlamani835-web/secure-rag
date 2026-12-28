"""Load the synthetic organisation (users, groups, documents, permissions) into
Postgres. Idempotent: it clears those tables first. Chunks and embeddings are
loaded by the ingestion step (day 2).

Usage:  python scripts/load_org.py [--org data/org]
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from securerag.db import connect  # noqa: E402
from securerag.migrate import migrate  # noqa: E402


def load(org: Path) -> dict:
    migrate()
    m = yaml.safe_load((org / "acl.yaml").read_text(encoding="utf-8"))
    with connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE doc_acl, chunks, documents, user_groups, users, groups CASCADE")
        cur.executemany("INSERT INTO groups(id) VALUES (%s)", [(g,) for g in m["groups"]])
        cur.executemany("INSERT INTO users(id, name) VALUES (%s, %s)",
                        [(u["id"], u["name"]) for u in m["users"]])
        cur.executemany("INSERT INTO user_groups(user_id, group_id) VALUES (%s, %s)",
                        [(u["id"], g) for u in m["users"] for g in u["groups"]])
        cur.executemany("INSERT INTO documents(id, title, source_path) VALUES (%s, %s, %s)",
                        [(d["id"], d["title"], d["path"]) for d in m["documents"]])
        cur.executemany(
            "INSERT INTO doc_acl(doc_id, principal_type, principal_id) VALUES (%s, %s, %s)",
            [(d["id"], a["type"], a["id"]) for d in m["documents"] for a in d["acl"]])
        counts = {}
        for t in ["users", "groups", "user_groups", "documents", "doc_acl"]:
            cur.execute(f"SELECT count(*) FROM {t}")
            counts[t] = cur.fetchone()[0]
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="data/org")
    print(load(Path(ap.parse_args().org)))
