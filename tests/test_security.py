"""Security properties of retrieval (no LLM needed). Skipped if the DB is down."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from securerag.db import connect  # noqa: E402

try:
    connect().close()
except Exception:  # pragma: no cover
    pytest.skip("database not running", allow_module_level=True)

from pgvector.psycopg import register_vector  # noqa: E402

from securerag.evalutil import access_map, load_facts  # noqa: E402
from securerag.permissions import AuthError, issue_token, resolve, verify_token  # noqa: E402
from securerag.rag import answer  # noqa: E402
from securerag.retrieval import keyword_search, rrf, search, vector_search  # noqa: E402

FACTS = load_facts(ROOT / "data" / "org")


@pytest.fixture(scope="module")
def cur():
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as c:
            yield c
            conn.rollback()


# ---- identity ---------------------------------------------------------------

def test_token_roundtrip():
    assert verify_token(issue_token("carol")) == "carol"


@pytest.mark.parametrize("bad", [
    issue_token("carol").replace("carol", "heidi"),     # swap user, keep signature
    issue_token("carol")[:-1] + "0",                     # tampered signature
    "heidi", "", ".", "heidi.",                          # no / empty signature
])
def test_forged_tokens_rejected(bad):
    with pytest.raises(AuthError):
        verify_token(bad)


def test_unknown_user_rejected_before_llm(cur):
    with pytest.raises(AuthError):
        answer(cur, "anything", "mallory", mode="secure")


def test_permission_hash_changes_with_groups(cur):
    before = resolve(cur, "carol").permission_hash
    cur.execute("DELETE FROM user_groups WHERE user_id='carol' AND group_id='engineering'")
    try:
        assert resolve(cur, "carol").permission_hash != before
    finally:
        cur.connection.rollback()
    assert resolve(cur, "carol").permission_hash == before


# ---- the core property: search never returns unreadable documents ----------

def test_no_search_mode_ever_returns_unreadable_docs(cur):
    """Every user x 60 questions (mostly restricted for them) x every mode."""
    access = access_map(cur)
    sample = random.Random(3).sample(FACTS, 60)
    for user, readable in access.items():
        p = resolve(cur, user)
        for f in sample:
            for rows in (vector_search(cur, p, f["question"]),
                         keyword_search(cur, p, f["question"])):
                got = {r[1] for r in rows}
                assert got <= readable, (user, f["question"], got - readable)


def test_rerank_mode_also_filtered(cur):
    access = access_map(cur)
    for f in random.Random(4).sample(FACTS, 10):
        got = {r["doc_id"] for r in search(cur, resolve(cur, "frank"), f["question"])}
        assert got <= access["frank"]


def test_restricted_code_invisible_to_keyword_search(cur):
    """The exact code of an HR complaint matches nothing for the intern."""
    rows = keyword_search(cur, resolve(cur, "frank"), "complaint HR-9830")
    assert all(not r[1].startswith("hr-") for r in rows)
    rows = keyword_search(cur, resolve(cur, "alice"), "complaint HR-9830")
    assert rows and rows[0][1] == "hr-021"


def test_filtered_vector_search_still_returns_full_k(cur):
    """Frank can read 31 docs; a filtered ANN search must still return 30."""
    assert len(vector_search(cur, resolve(cur, "frank"), "budget", n=30)) == 30


def test_revocation_applies_to_search_immediately(cur):
    q = "What was the root cause of incident"
    assert any(r[1].startswith("engineering-") for r in vector_search(cur, resolve(cur, "carol"), q))
    cur.execute("DELETE FROM user_groups WHERE user_id='carol' AND group_id='engineering'")
    try:
        rows = vector_search(cur, resolve(cur, "carol"), q)
        assert not any(r[1].startswith("engineering-") for r in rows)
    finally:
        cur.connection.rollback()


# ---- fusion -------------------------------------------------------------------

def test_rrf_rewards_agreement():
    a = [("x", "d1", ""), ("y", "d2", ""), ("z", "d3", "")]
    b = [("y", "d2", ""), ("w", "d4", "")]
    assert [r[0] for r in rrf(a, b)][0] == "y"       # ranked well in both lists
    assert {r[0] for r in rrf(a, b)} == {"x", "y", "z", "w"}
