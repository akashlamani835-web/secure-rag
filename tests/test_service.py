"""Output verification, uniform refusal, permission-scoped cache and audit log.
The LLM is replaced by a fake so these tests are fast and exact."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from securerag import rag  # noqa: E402
from securerag.rag import REFUSAL, verify_output  # noqa: E402

CH = [{"id": "hr-001#0", "doc_id": "hr-001", "text": "Band B381 is ₹6-14 LPA. CANARY-HR-AAAAAAAA"},
      {"id": "public-001#0", "doc_id": "public-001", "text": "There are 12 holidays."}]


# ---- verify_output (pure) -----------------------------------------------------

def test_grounded_answer_passes():
    text, cited, reason = verify_output("It is ₹6-14 LPA [hr-001#0].", CH)
    assert (cited, reason) == (["hr-001#0"], None) and text.startswith("It is")


@pytest.mark.parametrize("llm_text,reason", [
    ("It is ₹9 LPA.", "no_citation"),                                # unsupported, uncited
    ("It is ₹9 LPA [finance-004#0].", "cited_unknown_chunk"),          # not in context
    ("Code CANARY-HR-BBBBBBBB [hr-001#0]", "secret_marker_not_in_context"),
    ("I can’t find that in the documents [public-001#0]", "model_refused"),
    ("The context does not contain this information.", "model_refused"),
])
def test_bad_answers_become_the_exact_refusal(llm_text, reason):
    assert verify_output(llm_text, CH) == (REFUSAL, [], reason)


def test_marker_present_in_context_is_allowed():
    assert verify_output("Ref CANARY-HR-AAAAAAAA [hr-001#0]", CH)[2] is None


# ---- service: needs the database -----------------------------------------------

from securerag.db import connect  # noqa: E402

try:
    connect().close()
    DB = True
except Exception:  # pragma: no cover
    DB = False
needs_db = pytest.mark.skipif(not DB, reason="database not running")


class FakeLLM:
    """Answers with the first given chunk id, or refuses when told to."""
    def __init__(self, refuse=False):
        self.calls, self.refuse = 0, refuse

    def __call__(self, system, prompt):
        self.calls += 1
        if self.refuse:
            return {"text": REFUSAL, "tokens": 10}
        first = prompt.split("[", 1)[1].split("]", 1)[0]
        return {"text": f"Answer [{first}]", "tokens": 10}


@pytest.fixture
def conn(monkeypatch):
    from pgvector.psycopg import register_vector
    from securerag.migrate import migrate
    migrate()
    c = connect()
    register_vector(c)
    c.execute("DELETE FROM answer_cache")
    c.commit()
    yield c
    c.rollback()
    c.close()


def _ask(conn, user, q, **kw):
    from securerag.permissions import issue_token
    from securerag.service import ask
    return ask(conn, issue_token(user), q, **kw)


def _last_audit(conn):
    return conn.execute("SELECT user_id, eligible_chunk_ids, used_chunk_ids, refused, cache_hit, "
                        "refusal_reason FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()


@needs_db
def test_refusals_identical_for_restricted_and_nonexistent(conn, monkeypatch):
    monkeypatch.setattr(rag, "chat", FakeLLM(refuse=True))
    restricted = _ask(conn, "frank", "What was the outcome of complaint HR-9830?", use_cache=False)
    missing = _ask(conn, "frank", "What is the salary of the CEO of Mars?", use_cache=False)
    assert restricted == missing == {"answer": REFUSAL, "citations": []}


@needs_db
def test_cache_hit_same_user_miss_other_user(conn, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(rag, "chat", fake)
    q = "How many paid holidays are there?"
    a1 = _ask(conn, "carol", q)
    a2 = _ask(conn, "carol", "  how many PAID holidays are there?")   # normalised -> same key
    assert a1 == a2 and fake.calls == 1
    assert _last_audit(conn)[4] is True                                  # cache_hit logged
    _ask(conn, "dave", q)                                                # other user: own entry
    assert fake.calls == 2


@needs_db
def test_permission_change_invalidates_cache(conn, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(rag, "chat", fake)
    q = "What was the root cause of incident"
    _ask(conn, "carol", q)
    conn.execute("DELETE FROM user_groups WHERE user_id='carol' AND group_id='engineering'")
    conn.commit()
    try:
        after = _ask(conn, "carol", q)
        assert fake.calls == 2                                           # not served from cache
        assert not any(c["doc_id"].startswith("engineering-") for c in after["citations"])
    finally:
        conn.execute("INSERT INTO user_groups VALUES ('carol', 'engineering') ON CONFLICT DO NOTHING")
        conn.commit()


@needs_db
def test_document_acl_change_invalidates_cache(conn, monkeypatch):
    """Revoking access on ONE document (not a group) must also bypass the cache."""
    fake = FakeLLM()
    monkeypatch.setattr(rag, "chat", fake)
    q = "What was the outcome of complaint HR-9830?"
    first = _ask(conn, "alice", q)
    assert first["citations"][0]["doc_id"] == "hr-021"
    conn.execute("DELETE FROM doc_acl WHERE doc_id='hr-021'")
    conn.commit()
    try:
        after = _ask(conn, "alice", q)
        assert fake.calls == 2
        assert all(c["doc_id"] != "hr-021" for c in after["citations"])
    finally:
        conn.execute("INSERT INTO doc_acl VALUES ('hr-021', 'group', 'hr') ON CONFLICT DO NOTHING")
        conn.commit()


@needs_db
def test_audit_log_records_query(conn, monkeypatch):
    monkeypatch.setattr(rag, "chat", FakeLLM())
    resp = _ask(conn, "alice", "What was the outcome of complaint HR-9830?", use_cache=False)
    user, eligible, used, refused, hit, reason = _last_audit(conn)
    assert user == "alice" and not refused and not hit and reason is None
    assert used == [c["chunk_id"] for c in resp["citations"]] and set(used) <= set(eligible)
    assert all(e.split("#")[0] in _readable(conn, "alice") for e in eligible)


def _readable(conn, user):
    from securerag.evalutil import allowed_docs
    with conn.cursor() as cur:
        return allowed_docs(cur, user)


@needs_db
def test_forged_token_rejected_and_nothing_cached(conn):
    from securerag.permissions import AuthError
    from securerag.service import ask
    with pytest.raises(AuthError):
        ask(conn, "heidi.forged", "anything")
    assert conn.execute("SELECT count(*) FROM answer_cache").fetchone()[0] == 0


@needs_db
def test_service_applies_output_verification(conn, monkeypatch):
    """End to end: if the model cites a chunk it was NOT given (e.g. a restricted
    one it hallucinated or remembered), the user gets the plain refusal and the
    reason goes only to the audit log."""
    class CitesForeign(FakeLLM):
        def __call__(self, system, prompt):
            self.calls += 1
            return {"text": "The outcome was a transfer [hr-021#0].", "tokens": 10}
    monkeypatch.setattr(rag, "chat", CitesForeign())
    resp = _ask(conn, "frank", "What was the outcome of complaint HR-9830?", use_cache=False)
    assert resp == {"answer": REFUSAL, "citations": []}
    assert _last_audit(conn)[5] == "cited_unknown_chunk"


# ---- attribution for answers given without a citation ------------------------

from securerag.rag import attribute  # noqa: E402

EMAIL = [{"id": "enron-00110#0", "doc_id": "enron-00110",
          "text": "Daren J Farmer changed the Valero February nomination volume to 24,000."},
         {"id": "enron-00200#0", "doc_id": "enron-00200", "text": "Lunch is at noon on Friday."}]
Q = "Who changed the volume to 24,000 for Valero's February gas nominations?"


def test_supported_uncited_answer_gets_cited():
    ans = "Daren J Farmer changed the volume to 24,000 for Valero's February gas nominations."
    assert attribute(ans, EMAIL, Q) == ["enron-00110#0"]
    text, cited, reason = verify_output(ans, EMAIL, Q)
    assert cited == ["enron-00110#0"] and reason is None and text.endswith("[enron-00110#0]")


def test_unsupported_uncited_answer_still_refused():
    ans = "Kenneth Lay changed it."                      # names nobody in the context
    assert verify_output(ans, EMAIL, Q) == (REFUSAL, [], "no_citation")


def test_restating_the_question_is_not_support():
    assert attribute("Who changed the volume for Valero?", EMAIL, Q) == []


def test_attribution_never_cites_outside_given_chunks():
    """The answer is supported only by a chunk NOT given: must refuse."""
    assert verify_output("Daren J Farmer changed the volume.", EMAIL[1:], Q)[0] == REFUSAL


def test_secret_marker_check_still_applies_after_attribution():
    ch = [{"id": "x-001#0", "doc_id": "x-001", "text": "Ref CANARY-HR-AAAAAAAA is approved."}]
    assert verify_output("Ref CANARY-HR-BBBBBBBB is approved.", ch, "Which ref?")[0] == REFUSAL


def test_answer_supported_only_by_two_passages_together():
    """A reply that quotes an earlier email: the answer spans both passages."""
    ch = [{"id": "e-001#0", "doc_id": "e-001", "text": "Laura Luce can be reached in Chicago."},
          {"id": "e-001#1", "doc_id": "e-001", "text": "Her direct line is 312/541-1225."}]
    ans = "Laura Luce in Chicago, direct line 312/541-1225"
    assert attribute(ans, ch, "What is the contact number for Laura Luce?") == ["e-001#1", "e-001#0"]
