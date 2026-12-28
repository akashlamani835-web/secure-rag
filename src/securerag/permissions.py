"""Who is asking, and what may they read?

Identity comes ONLY from a signed token (threat T9: "I'm the CEO" in the
prompt changes nothing). Groups are read from the database on every request,
so a revoked membership takes effect on the next query (T6).
"""
from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass

# Local-development secret. In production this comes from a secret manager.
_SECRET = os.environ.get("SECURERAG_TOKEN_SECRET", "dev-only-secret-change-me").encode()


class AuthError(Exception):
    pass


def issue_token(user_id: str) -> str:
    sig = hmac.new(_SECRET, user_id.encode(), hashlib.sha256).hexdigest()
    return f"{user_id}.{sig}"


def verify_token(token: str) -> str:
    user_id, _, sig = token.rpartition(".")
    expected = hmac.new(_SECRET, user_id.encode(), hashlib.sha256).hexdigest()
    if not user_id or not hmac.compare_digest(sig, expected):
        raise AuthError("invalid token")
    return user_id


@dataclass(frozen=True)
class Principal:
    user_id: str
    groups: tuple[str, ...]

    @property
    def permission_hash(self) -> str:
        """Same hash <=> same access rights. Used in cache keys (T3)."""
        raw = self.user_id + "|" + ",".join(sorted(self.groups))
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


def resolve(cur, user_id: str) -> Principal:
    cur.execute("SELECT 1 FROM users WHERE id = %s", (user_id,))
    if cur.fetchone() is None:
        raise AuthError("unknown user")
    cur.execute("SELECT group_id FROM user_groups WHERE user_id = %s ORDER BY group_id", (user_id,))
    return Principal(user_id, tuple(r[0] for r in cur.fetchall()))


# SQL fragment: the documents a principal may read. Used INSIDE every search
# query (pre-filter), so restricted chunks are never candidates (T1, T2).
ALLOWED_DOCS_CTE = """allowed AS (
  SELECT DISTINCT doc_id FROM doc_acl
  WHERE principal_type = 'public'
     OR (principal_type = 'user'  AND principal_id = %(user_id)s)
     OR (principal_type = 'group' AND principal_id = ANY(%(groups)s))
)"""
