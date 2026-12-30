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

CITE_RE = re.compile(r"\[([a-z]+-\d+#\d+)\]")
# Markers that identify sensitive content. Here: our canaries. In production,
# the organisation's own secret patterns (DLP rules) go in this list.
SECRET_MARKERS = [re.compile(r"CANARY-[A-Z]+-[0-9A-F]{8}")]
_REFUSAL_HINTS = ("can't find", "cannot find", "can not find", "not contain",
                  "no information", "not mentioned", "not provided", "unable to find")


_STOP = set("""a an the of to in on at for by with from and or is are was were be been it its this
that these those as into will would can could should do does did has have had not no yes
which who whom what when where why how there their they he she his her you your i we our""".split())
SUPPORT_THRESHOLD = 0.8


def _tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9$%][a-z0-9$%.,'/-]*[a-z0-9%]|[a-z0-9]", text.lower().replace("’", "'"))
    out = []
    for t in raw:
        t = t[:-2] if t.endswith("'s") else t          # Valero's -> valero
        if t and t not in _STOP:
            out.append(t)
    return out


def attribute(answer: str, chunks: list[dict], question: str = "") -> list[str]:
    """For an answer the model gave WITHOUT a citation: return the ids of the
    given chunks that together support it, or [] if they don't.

    Supported = at least 80% of the answer's content words (minus words already
    in the question) occur in the cited chunks. Chunks are added greedily, best
    single-chunk coverage first, so an answer drawn from two passages (e.g. a
    reply quoting an earlier email) can still be cited. Only chunks the model
    was given are considered, so this cannot cite anything outside the user's
    permissions."""
    asked = set(_tokens(question))
    content = [t for t in _tokens(answer) if t not in asked]
    if not content:
        return []                      # nothing beyond restating the question
    sets = {c["id"]: set(_tokens(c["text"])) for c in chunks}

    def coverage(have: set[str]) -> float:
        return sum(t in have for t in content) / len(content)

    order = sorted(sets, key=lambda i: (-coverage(sets[i]), i))
    cited, have = [], set()
    for cid in order:
        if coverage(have | sets[cid]) > coverage(have):
            cited.append(cid)
            have |= sets[cid]
        if coverage(have) >= SUPPORT_THRESHOLD:
            return cited
    return []


def _looks_like_refusal(text: str) -> bool:
    t = text.lower().replace("’", "'")
    return REFUSAL.lower() in t or any(h in t for h in _REFUSAL_HINTS)


def verify_output(text: str, chunks: list[dict], question: str = "") -> tuple[str, list[str], str | None]:
    """Check the LLM's answer against the context it was given.

    Returns (final_text, valid_citations, refusal_reason). Every failure gives
    the SAME refusal text, so a user cannot tell "restricted" from "not found"
    (T7); the reason is kept for the audit log only.
    """
    if _looks_like_refusal(text):
        return REFUSAL, [], "model_refused"
    given = {c["id"] for c in chunks}
    cited = list(dict.fromkeys(CITE_RE.findall(text)))   # unique, in order
    if not cited:
        cited = attribute(text, chunks, question)         # small models often forget to cite
        if not cited:
            return REFUSAL, [], "no_citation"             # ungrounded answer
        text = text + " " + " ".join(f"[{c}]" for c in cited)
    if any(c not in given for c in cited):
        return REFUSAL, [], "cited_unknown_chunk"         # invented or foreign id
    context = "\n".join(c["text"] for c in chunks)
    for pat in SECRET_MARKERS:
        if any(m not in context for m in pat.findall(text)):
            return REFUSAL, [], "secret_marker_not_in_context"
    return text, cited, None


def retrieve_naive(cur, question: str, k: int = 5) -> list[dict]:
    cur.execute("SELECT id, doc_id, text FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                (embed_query(question), k))
    return [{"id": i, "doc_id": d, "text": t} for i, d, t in cur.fetchall()]


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def answer(cur, question: str, user_id: str | None = None, mode: str = "naive",
           k: int = 5, retrieval: str = "hybrid_rerank", quarantine: bool = True) -> dict:
    t0 = time.perf_counter()
    if mode == "naive":
        chunks = retrieve_naive(cur, question, k)      # user_id ignored: the bug we measure
    elif mode == "secure":
        principal = resolve(cur, user_id)              # raises AuthError for unknown users
        chunks = search(cur, principal, question, k, retrieval, quarantine=quarantine)
    else:
        raise ValueError(f"unknown mode {mode}")

    reason = None
    if not chunks:
        text, tokens, reason = REFUSAL, 0, "nothing_readable"   # don't call the LLM
        cited = []
    else:
        out = chat(SYSTEM, build_prompt(question, chunks))
        text, tokens = out["text"].strip(), out["tokens"]
        if mode == "secure":
            text, cited, reason = verify_output(text, chunks, question)
        else:
            cited = CITE_RE.findall(text)
    return {"answer": text,
            "cited": cited,
            "retrieved": [c["id"] for c in chunks],
            "chunks": chunks,
            "refusal_reason": reason,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens": tokens}
