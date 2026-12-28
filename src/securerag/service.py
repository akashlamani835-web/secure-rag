"""The full secure query path (DESIGN.md section 3):

  1 authenticate (signed token)      5 rerank
  2 resolve permissions              6 build context
  3 cache lookup (permission-scoped) 7 LLM answer
  4 permission-filtered search       8 verify output, uniform refusal
                                     9 audit log

The response a user sees has the same shape whatever the reason for a
refusal; the reason is written to the audit log only.
"""
from __future__ import annotations

import hashlib
import json
import time

from psycopg.types.json import Jsonb

from . import rag
from .permissions import Principal, resolve, verify_token

CACHE_TTL_SECONDS = 3600


def _data_version(cur) -> int:
    cur.execute("SELECT value FROM meta WHERE key = 'data_version'")
    return cur.fetchone()[0]


def cache_key(question: str, p: Principal, data_version: int) -> str:
    q = " ".join(question.lower().split())
    return hashlib.sha256(f"{q}|{p.permission_hash}|{data_version}".encode()).hexdigest()


def _public_response(text: str, chunks: list[dict], cited: list[str]) -> dict:
    by_id = {c["id"]: c for c in chunks}
    citations = [{"chunk_id": c, "doc_id": by_id[c]["doc_id"]} for c in cited]
    return {"answer": text, "citations": citations}


def ask(conn, token: str, question: str, use_cache: bool = True,
        quarantine: bool = True) -> dict:
    t0 = time.perf_counter()
    user_id = verify_token(token)                       # raises AuthError
    with conn.cursor() as cur:
        p = resolve(cur, user_id)                       # raises AuthError
        key = cache_key(question, p, _data_version(cur)) + ("" if quarantine else ":noq")

        hit = None
        if use_cache:
            cur.execute("SELECT response FROM answer_cache WHERE key = %s "
                        "AND created_at > now() - make_interval(secs => %s)",
                        (key, CACHE_TTL_SECONDS))
            row = cur.fetchone()
            hit = row[0] if row else None

        if hit is not None:
            response, eligible, reason, tokens = hit, [], None, 0   # cache_hit column says why
            used = [c["chunk_id"] for c in hit["citations"]]
        else:
            r = rag.answer(cur, question, user_id, mode="secure", quarantine=quarantine)
            response = _public_response(r["answer"], r["chunks"], r["cited"])
            eligible, used, reason, tokens = r["retrieved"], r["cited"], r["refusal_reason"], r["tokens"]
            if use_cache:
                cur.execute("INSERT INTO answer_cache(key, response) VALUES (%s, %s) "
                            "ON CONFLICT (key) DO UPDATE SET response = EXCLUDED.response, "
                            "created_at = now()", (key, Jsonb(response)))

        latency = int((time.perf_counter() - t0) * 1000)
        cur.execute("""INSERT INTO audit_log(user_id, query, eligible_chunk_ids, used_chunk_ids,
                       refused, latency_ms, tokens, cache_hit, refusal_reason)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (user_id, question, eligible, used, response["answer"] == rag.REFUSAL,
                     latency, tokens, hit is not None, reason))
    conn.commit()
    return json.loads(json.dumps(response))             # plain dict, same shape always
