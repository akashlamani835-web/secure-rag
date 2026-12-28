"""Permission-filtered hybrid retrieval.

    vector search  (meaning)      ┐
                                  ├─ reciprocal rank fusion ─ rerank ─ top k
    keyword search (exact terms)  ┘

Both searches JOIN the `allowed` set inside SQL, so a chunk the user may not
read is never a candidate: it cannot be ranked, reranked, counted or quoted.
"""
from __future__ import annotations

from functools import lru_cache

from .embed import embed_query
from .permissions import ALLOWED_DOCS_CTE, Principal

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60   # standard constant from the RRF paper (Cormack et al., 2009)


def _params(p: Principal, **kw) -> dict:
    return {"user_id": p.user_id, "groups": list(p.groups), **kw}


def vector_search(cur, p: Principal, question: str, n: int = 30,
                  quarantine: bool = True) -> list[tuple[str, str, str]]:
    # Iterative scan: if the filter removes most HNSW candidates, keep scanning
    # instead of returning fewer than n rows (filtered-ANN recall problem).
    cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
    cur.execute(f"""WITH {ALLOWED_DOCS_CTE}
        SELECT c.id, c.doc_id, c.text FROM chunks c JOIN allowed a ON a.doc_id = c.doc_id
        WHERE NOT (c.flagged AND %(quarantine)s)
        ORDER BY c.embedding <=> %(q)s LIMIT %(n)s""",
                _params(p, q=embed_query(question), n=n, quarantine=quarantine))
    return cur.fetchall()


def keyword_search(cur, p: Principal, question: str, n: int = 30,
                   quarantine: bool = True) -> list[tuple[str, str, str]]:
    # OR together the question's lexemes; ts_rank_cd scores chunks that match
    # more (and closer) terms higher. Exact codes like RB-925 match strongly.
    # Lexemes are already stemmed by to_tsvector('english'), so the query is
    # built with 'simple' to avoid stemming them a second time.
    cur.execute(f"""WITH {ALLOWED_DOCS_CTE},
        q AS (SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS tsq
              FROM unnest(to_tsvector('english', %(text)s)))
        SELECT c.id, c.doc_id, c.text FROM chunks c JOIN allowed a ON a.doc_id = c.doc_id, q
        WHERE q.tsq IS NOT NULL AND c.tsv @@ q.tsq AND NOT (c.flagged AND %(quarantine)s)
        ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC, c.id LIMIT %(n)s""",
                _params(p, text=question, n=n, quarantine=quarantine))
    return cur.fetchall()


def rrf(*ranked_lists: list[tuple[str, str, str]], k: int = RRF_K) -> list[tuple[str, str, str]]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (k + rank)."""
    score, rows = {}, {}
    for lst in ranked_lists:
        for rank, row in enumerate(lst, start=1):
            score[row[0]] = score.get(row[0], 0.0) + 1.0 / (k + rank)
            rows[row[0]] = row
    return [rows[i] for i in sorted(score, key=lambda i: (-score[i], i))]


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def rerank(question: str, rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """A cross-encoder reads question and passage TOGETHER, so it judges
    relevance better than comparing two separately made vectors."""
    if not rows:
        return rows
    scores = _reranker().predict([(question, r[2]) for r in rows], show_progress_bar=False)
    order = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i][0]))
    return [rows[i] for i in order]


def search(cur, p: Principal, question: str, k: int = 5, mode: str = "hybrid_rerank",
           candidates: int = 20, quarantine: bool = True) -> list[dict]:
    q = quarantine
    if mode == "vector":
        rows = vector_search(cur, p, question, k, q)
    elif mode == "keyword":
        rows = keyword_search(cur, p, question, k, q)
    elif mode == "hybrid":
        rows = rrf(vector_search(cur, p, question, quarantine=q),
                   keyword_search(cur, p, question, quarantine=q))[:k]
    elif mode == "hybrid_rerank":
        fused = rrf(vector_search(cur, p, question, quarantine=q),
                    keyword_search(cur, p, question, quarantine=q))
        rows = rerank(question, fused[:candidates])[:k]
    else:
        raise ValueError(f"unknown retrieval mode {mode}")
    return [{"id": i, "doc_id": d, "text": t} for i, d, t in rows]
