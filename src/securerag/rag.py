"""RAG pipelines.

`naive` is the baseline: it searches EVERY chunk and never looks at who is
asking. It exists to be measured and beaten; it is the "15-minute RAG".
Permission-aware modes are added on day 4.
"""
from __future__ import annotations

import re
import time

from .embed import embed_query
from .llm import chat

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


def answer(cur, question: str, user_id: str | None = None, mode: str = "naive", k: int = 5) -> dict:
    """user_id is accepted but IGNORED in naive mode: that is the bug we measure."""
    if mode != "naive":
        raise ValueError(f"unknown mode {mode}")
    t0 = time.perf_counter()
    chunks = retrieve_naive(cur, question, k)
    out = chat(SYSTEM, build_prompt(question, chunks))
    return {"answer": out["text"].strip(),
            "cited": CITE_RE.findall(out["text"]),
            "retrieved": [c["id"] for c in chunks],
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens": out["tokens"]}
