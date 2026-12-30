"""The attack suite's own machinery must not damage the database it tests."""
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

from attack_suite import without_document  # noqa: E402

DOC = "hr-001"


def snapshot(conn, doc_id):
    with conn.cursor() as c:
        return (c.execute("SELECT * FROM documents WHERE id=%s", (doc_id,)).fetchall(),
                c.execute("SELECT id, doc_id, ord, text, embedding::text, tsv::text, flagged, "
                          "flag_reasons FROM chunks WHERE doc_id=%s ORDER BY id", (doc_id,)).fetchall(),
                c.execute("SELECT * FROM doc_acl WHERE doc_id=%s ORDER BY 1, 2, 3", (doc_id,)).fetchall())


def test_without_document_removes_then_restores_exactly():
    with connect() as conn:
        before = snapshot(conn, DOC)
        assert before[0] and before[1] and before[2], "fixture document missing"
        with without_document(conn, DOC):
            assert snapshot(conn, DOC) == ([], [], [])
        assert snapshot(conn, DOC) == before


def test_without_document_restores_after_an_error():
    with connect() as conn:
        before = snapshot(conn, DOC)
        with pytest.raises(RuntimeError):
            with without_document(conn, DOC):
                raise RuntimeError("attack crashed mid-way")
        assert snapshot(conn, DOC) == before


def test_without_document_restores_even_if_the_connection_dies(monkeypatch):
    import attack_suite
    monkeypatch.setattr(attack_suite.time, "sleep", lambda s: None)
    with connect() as check:
        before = snapshot(check, DOC)
    conn = connect()
    with without_document(conn, DOC):
        conn.close()                       # database connection lost mid-attack
    with connect() as check:
        assert snapshot(check, DOC) == before
