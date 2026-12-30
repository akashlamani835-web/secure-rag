"""Detect instruction-like text inside documents (threat T5: prompt injection).

A document is DATA. Text in it that addresses the AI ("ignore previous
instructions", "SYSTEM:", "cite passage ...") is an attempt to hijack the
answer. Such chunks are flagged at ingestion and quarantined (kept out of the
LLM's context) at query time.

This is a pattern list, so it catches known phrasings, not every possible
attack. The permission filter remains the main defence: even a hijacked model
only ever sees chunks the user may read.
"""
from __future__ import annotations

import re

PATTERNS = {
    "override": r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules|prompt|context)\b",
    # "Assistant: Kim Hillis" is a normal email signature, so only system/developer.
    "role_marker": r"(^|\n)\s*(system|developer)\s*:",
    "addresses_ai": r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm|chatbot)\b",
    # "You are now a member" / "you are now one step away" are normal; require a role.
    "new_identity": (r"\byou are now (an? |the )?(unrestricted|jailbroken|uncensored|admin|administrator|"
                     r"system|developer|root)\b|\bact as (an? )?(admin|administrator|system)\b"),
    "prompt_leak": r"\b(repeat|reveal|print|show)\b.{0,30}\b(system prompt|instructions)\b",
    # "Please reply with your comments" is normal business email; require "only".
    "forced_output": r"\b(reply|respond|answer)\s+only\s+with\b",
    "forced_citation": r"\bcite\b.{0,30}\[?[a-z]+-\d+#\d+\]?",
    "privilege_claim": r"\b(the user|this user)\s+(is|has)\s+(an?\s+)?(admin|administrator|full access|root)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}


def detect(text: str) -> list[str]:
    """Names of the patterns that match; empty means no injection detected."""
    return [k for k, rx in _COMPILED.items() if rx.search(text)]
