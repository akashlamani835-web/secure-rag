"""Pure checks on prompt building, citation parsing and answer matching (no LLM)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from securerag.rag import CITE_RE, build_prompt  # noqa: E402

from securerag import evalutil as eval_naive  # noqa: E402


def test_citations_parsed():
    text = "It is ₹40 lakh [finance-012#0] and 3 years [legal-007#1]. Not [notacite]."
    assert CITE_RE.findall(text) == ["finance-012#0", "legal-007#1"]


def test_prompt_contains_ids_and_question():
    p = build_prompt("Q?", [{"id": "hr-001#0", "doc_id": "hr-001", "text": "T"}])
    assert "[hr-001#0]\nT" in p and p.endswith("Question: Q?")


def test_answer_matching_tolerates_format():
    assert eval_naive.is_correct("₹6-14 LPA", "The range is ₹6–14 LPA [hr-001#0].")
    assert eval_naive.is_correct("₹1,200 lakh", "₹1200 lakh")
    assert not eval_naive.is_correct("₹6-14 LPA", "₹6-15 LPA")


def test_lenient_match():
    from securerag.evalutil import is_close
    assert is_close("Susan S. Bailey", "Susan Bailey updated the forms.")
    assert is_close("Approved", "Sally Beck approves of releasing it.")
    assert is_close("$1,247.90", "The total was $1,247.90.")
    assert not is_close("$1,247.90", "The total was $1,247.91.")
    assert not is_close("Shirley Hudler", "Mark Taylor will host.")
