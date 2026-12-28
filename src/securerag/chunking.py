"""Split a document into chunks for retrieval.

Strategy:
1. Split on blank lines into paragraphs (keeps sentences that belong together).
2. Pack whole paragraphs into a chunk until it would exceed `max_words`.
3. A single paragraph longer than `max_words` is cut into overlapping word
   windows, so no text is lost at the cut.
4. Every chunk starts with the document title, so a chunk is understandable
   on its own ("contextual header") and retrieval can match on the title.
"""
from __future__ import annotations


def split_title(text: str) -> tuple[str, str]:
    """Return (title, body). The title is a leading '# ' line, if present."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# "):
        return lines[0][2:].strip(), "\n".join(lines[1:]).strip()
    return "", text.strip()


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
    return out


def chunk_text(text: str, max_words: int = 200, overlap: int = 40) -> list[str]:
    if not 0 <= overlap < max_words:
        raise ValueError("need 0 <= overlap < max_words")
    title, body = split_title(text)
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]

    pieces: list[str] = []      # each piece is <= max_words
    for p in paragraphs:
        words = p.split()
        if len(words) <= max_words:
            pieces.append(p)
        else:
            pieces.extend(" ".join(w) for w in _windows(words, max_words, overlap))

    chunks, current, count = [], [], 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > max_words:
            chunks.append("\n\n".join(current))
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        chunks.append("\n\n".join(current))

    if not chunks:              # title-only or empty document
        chunks = [""]
    header = f"{title}\n\n" if title else ""
    return [(header + c).strip() for c in chunks]
