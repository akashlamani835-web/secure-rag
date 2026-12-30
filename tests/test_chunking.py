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


def test_email_header_block_repeated_on_every_chunk():
    body = "\n\n".join(" ".join(["w"] * 150) for _ in range(3))
    text = "# Subject line\n\nFrom: a.b@x.com\nTo: c@x.com\nDate: 2001-01-02\n\n" + body
    chunks = chunk_text(text, max_words=200, overlap=40)
    assert len(chunks) == 3
    for c in chunks:
        assert c.startswith("Subject line\n\nFrom: a.b@x.com\nTo: c@x.com\nDate: 2001-01-02\n\n")


def test_ordinary_first_paragraph_is_not_treated_as_metadata():
    chunks = chunk_text("# T\n\nNote: this is prose, not a header.\nIt continues here.\n\nMore.")
    assert chunks == ["T\n\nNote: this is prose, not a header.\nIt continues here.\n\nMore."]


def test_long_recipient_line_is_capped_in_the_repeated_header():
    to = "To: " + ", ".join(f"p{i}@x.com" for i in range(300))
    doc = f"# S\n\nFrom: a@x.com\n{to}\nDate: 2001-01-01\n\n" + "body words here. " * 200
    chunks = chunk_text(doc)
    assert len(chunks) > 1
    for c in chunks:
        header = c.split("\n\n")[1].splitlines()
        assert header[0] == "From: a@x.com" and header[2] == "Date: 2001-01-01"
        assert header[1].endswith("(+289 more)") and len(header[1].split()) == 12 + 2


def test_header_counts_against_the_word_budget():
    meta = "From: a@x.com\nTo: b@x.com\nDate: 2001-01-01"          # 6 words
    doc = f"# S\n\n{meta}\n\n" + " ".join(f"w{i}" for i in range(500))
    for c in chunk_text(doc, max_words=100, overlap=10):
        assert len(c.split("\n\n", 2)[2].split()) <= 100 - 6


def test_token_cap_halves_oversized_chunks_and_keeps_every_word():
    count = lambda t: len(t) // 4                                  # fake tokenizer
    body = " ".join(f"someone{i}@example.com" for i in range(150))  # 150 words, many tokens
    doc = f"# S\n\n{body}"
    plain = chunk_text(doc)
    capped = chunk_text(doc, count_tokens=count, max_tokens=200)
    assert len(plain) == 1 and count(plain[0]) > 200
    assert len(capped) > 1 and all(count(c) <= 200 for c in capped)
    words = [w for c in capped for w in c.split("\n\n", 1)[1].split()]
    assert words == body.split()                                   # nothing lost, order kept


def test_token_cap_leaves_chunks_under_the_limit_untouched():
    doc = "# T\n\nFirst paragraph.\n\nSecond paragraph."
    assert chunk_text(doc, count_tokens=lambda t: len(t.split()), max_tokens=512) == chunk_text(doc)
