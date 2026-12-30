"""Split a document into chunks for retrieval.

Strategy:
1. Split on blank lines into paragraphs (keeps sentences that belong together).
2. Pack whole paragraphs into a chunk until it would exceed `max_words`.
3. A single paragraph longer than `max_words` is cut into overlapping word
   windows, so no text is lost at the cut.
4. Every chunk starts with the document title, so a chunk is understandable
   on its own ("contextual header") and retrieval can match on the title.
5. If the body starts with a metadata block ("From: ...", "Date: ..." lines,
   as in an email), that block is copied onto every chunk too. Otherwise a
   later chunk of a long forwarded email has no idea who actually sent it,
   and the model names a sender quoted inside the thread instead.
   Each metadata line is capped at `META_LINE_WORDS` words ("To:" lists of
   hundreds of people would otherwise be repeated on every chunk), and the
   header counts against the chunk's word budget, so chunks stay bounded.
6. Words are a poor proxy for tokens: 200 "words" of pasted address lists can
   be 2,000 tokens, and the embedding model silently ignores everything past
   its limit. Given the model's own `count_tokens`, any chunk over `max_tokens`
   is halved until it fits. Chunks already under the limit are not touched.
"""
from __future__ import annotations

import re
from typing import Callable

_META_LINE = re.compile(r"^[A-Z][A-Za-z-]{1,20}: \S")
META_LINE_WORDS = 12


def _cap_line(line: str, limit: int = META_LINE_WORDS) -> str:
    words = line.split()
    if len(words) <= limit:
        return line
    return " ".join(words[:limit]) + f" (+{len(words) - limit} more)"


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


def chunk_text(text: str, max_words: int = 200, overlap: int = 40,
               count_tokens: Callable[[str], int] | None = None,
               max_tokens: int = 512) -> list[str]:
    if not 0 <= overlap < max_words:
        raise ValueError("need 0 <= overlap < max_words")
    title, body = split_title(text)
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    meta = ""
    if paragraphs and all(_META_LINE.match(l) for l in paragraphs[0].splitlines()):
        # repeated on every chunk below, so it is capped
        meta = "\n".join(_cap_line(l) for l in paragraphs.pop(0).splitlines())

    # the body gets what the header leaves, but never less than half the budget
    budget = max(max_words - len(meta.split()), max_words // 2)
    overlap = min(overlap, budget - 1)      # unchanged when there is no header
    pieces: list[str] = []      # each piece is <= budget
    for p in paragraphs:
        words = p.split()
        if len(words) <= budget:
            pieces.append(p)
        else:
            pieces.extend(" ".join(w) for w in _windows(words, budget, overlap))

    chunks, current, count = [], [], 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > budget:
            chunks.append("\n\n".join(current))
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        chunks.append("\n\n".join(current))

    if not chunks:              # title-only or empty document
        chunks = [""]
    header = "".join(f"{h}\n\n" for h in (title, meta) if h)
    if count_tokens is not None:
        chunks = [part for c in chunks for part in _fit(header, c, count_tokens, max_tokens)]
    return [(header + c).strip() for c in chunks]


def _fit(header: str, body: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    """Halve `body` until header + each half is within `max_tokens`."""
    words = body.split()
    if len(words) <= 1 or count_tokens((header + body).strip()) <= max_tokens:
        return [body]
    if count_tokens(header.strip()) >= max_tokens:      # splitting cannot help
        return [body]
    mid = len(words) // 2
    return (_fit(header, " ".join(words[:mid]), count_tokens, max_tokens)
            + _fit(header, " ".join(words[mid:]), count_tokens, max_tokens))
