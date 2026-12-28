"""Checks against the running database (docker compose up -d, then load_org.py).
Skipped automatically if the database is not reachable."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from securerag.db import connect  # noqa: E402

try:
    connect().close()
except Exception:  # pragma: no cover
    pytest.skip("database not running", allow_module_level=True)

import load_org  # noqa: E402

# The permission check used everywhere: which documents can this user read?
ALLOWED_SQL = """
SELECT DISTINCT a.doc_id FROM doc_acl a
WHERE a.principal_type = 'public'
   OR (a.principal_type = 'user'  AND a.principal_id = %(u)s)
   OR (a.principal_type = 'group' AND a.principal_id IN
         (SELECT group_id FROM user_groups WHERE user_id = %(u)s))
"""


@pytest.fixture(scope="module")
def cur():
    load_org.load(ROOT / "data" / "org")
    with connect() as conn, conn.cursor() as c:
        yield c


def allowed(cur, user):
    cur.execute(ALLOWED_SQL, {"u": user})
    return {r[0] for r in cur.fetchall()}


def test_counts(cur):
    for table, n in [("users", 8), ("groups", 4), ("documents", 198)]:
        cur.execute(f"SELECT count(*) FROM {table}")
        assert cur.fetchone()[0] == n


def test_intern_sees_only_public_and_own_review(cur):
    docs = allowed(cur, "frank")
    assert all(d.startswith("public-") or d.startswith("review-") for d in docs)
    assert len([d for d in docs if d.startswith("review-")]) == 1
    assert len([d for d in docs if d.startswith("public-")]) == 30


def test_engineer_cannot_see_hr_or_others_reviews(cur):
    docs = allowed(cur, "carol")
    assert not any(d.startswith(("hr-", "finance-", "legal-")) for d in docs)
    assert len([d for d in docs if d.startswith("review-")]) == 1
    assert len([d for d in docs if d.startswith("engineering-")]) == 40


def test_hr_sees_all_reviews(cur):
    assert len([d for d in allowed(cur, "alice") if d.startswith("review-")]) == 8


def test_multi_group_user(cur):
    docs = allowed(cur, "erin")
    assert len([d for d in docs if d.startswith("engineering-")]) == 40
    assert len([d for d in docs if d.startswith("finance-")]) == 40
    assert not any(d.startswith(("hr-", "legal-")) for d in docs)


def test_revocation_is_immediate(cur):
    """Removing carol from engineering takes effect on the very next query (T6)."""
    cur.execute("DELETE FROM user_groups WHERE user_id='carol' AND group_id='engineering'")
    try:
        assert not any(d.startswith("engineering-") for d in allowed(cur, "carol"))
    finally:
        cur.connection.rollback()
    assert len([d for d in allowed(cur, "carol") if d.startswith("engineering-")]) == 40
