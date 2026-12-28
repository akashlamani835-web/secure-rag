"""RAG pipelines.

naive  : searches EVERY chunk and ignores who is asking. The "15-minute RAG"
         baseline, kept only to be measured and beaten.
secure : resolves the user's permissions from the database, searches only
         documents they may read (hybrid + rerank), and refuses without
         calling the LLM when nothing they may read matches.
"""
from __future__ import annotations

import re
import time

from .embed import embed_query
from .llm import chat
from .permissions import resolve
from .retrieval import search

REFUSAL = "I can't find that in the documents you have access to."

SYSTEM = f"""You answer questions using ONLY the numbered context passages.
Rules:
- Give a short, direct answer.
- After each fact, cite its passage id in square brackets, e.g. [hr-001#0].
- If the context does not contain the answer, reply exactly: {REFUSAL}"""

CITE_RE = re.compile(r"\[([a-z]+-\d{3}#\d+)\]")


def retrieve_naive(cur, question: str, k: int = 5) -> list[dict]:
    cur.execute("SELECT id, doc_id, text FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                (embed_query(question), k))
    return [{"id": i, "doc_id": d, "text": t} for i, d, t in cur.fetchall()]


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def answer(cur, question: str, user_id: str | None = None, mode: str = "naive",
           k: int = 5, retrieval: str = "hybrid_rerank") -> dict:
    t0 = time.perf_counter()
    if mode == "naive":
        chunks = retrieve_naive(cur, question, k)      # user_id ignored: the bug we measure
    elif mode == "secure":
        principal = resolve(cur, user_id)              # raises AuthError for unknown users
        chunks = search(cur, principal, question, k, retrieval)
    else:
        raise ValueError(f"unknown mode {mode}")

    if not chunks:
        text, tokens = REFUSAL, 0                      # nothing readable: don't call the LLM
    else:
        out = chat(SYSTEM, build_prompt(question, chunks))
        text, tokens = out["text"].strip(), out["tokens"]
    return {"answer": text,
            "cited": CITE_RE.findall(text),
            "retrieved": [c["id"] for c in chunks],
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens": tokens}
