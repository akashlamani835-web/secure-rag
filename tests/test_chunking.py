import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from securerag.chunking import chunk_text, split_title  # noqa: E402


def body_words(chunks, title):
    """Words of the chunks with the repeated title header removed."""
    out = []
    for c in chunks:
        assert c.startswith(title)
        out.append(c[len(title):].split())
    return out


def test_split_title():
    assert split_title("# Hello\n\nbody") == ("Hello", "body")
    assert split_title("no title here") == ("", "no title here")


def test_short_doc_is_one_chunk_with_title():
    chunks = chunk_text("# T\n\nPara one.\n\nPara two.")
    assert chunks == ["T\n\nPara one.\n\nPara two."]


def test_paragraphs_packed_without_splitting():
    p = " ".join(["w"] * 60)
    chunks = chunk_text("# T\n\n" + "\n\n".join([p] * 5), max_words=130, overlap=10)
    # 60+60 fits in 130, a third does not -> [2, 2, 1] paragraphs
    assert [c.count("\n\n") for c in chunks] == [2, 2, 1]


def test_long_paragraph_windows_cover_everything_with_overlap():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text("# T\n\n" + " ".join(words), max_words=200, overlap=40)
    parts = body_words(chunks, "T")
    assert all(len(p) <= 200 for p in parts)
    assert parts[0][-40:] == parts[1][:40]                 # overlap is real
    seen = [w for p in parts for w in p]
    assert set(seen) == set(words)                         # nothing lost
    assert seen[-1] == "w499"


def test_every_chunk_within_limit_plus_title():
    text = "# Title words here\n\n" + "\n\n".join(" ".join(["x"] * n) for n in [10, 250, 30, 199, 5])
    for c in chunk_text(text, max_words=200, overlap=40):
        assert len(c.split()) <= 200 + 3


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("x", max_words=10, overlap=10)
