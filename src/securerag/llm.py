"""Minimal client for a local Ollama server (no extra dependencies).

Deterministic settings (temperature 0, fixed seed) so evaluation runs are
repeatable. Model and URL can be changed with OLLAMA_MODEL / OLLAMA_URL.
"""
from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")


def chat(system: str, user: str, *, model: str = MODEL, timeout: float = 300) -> dict:
    body = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": 0, "num_ctx": 4096},
    }
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return {"text": out["message"]["content"],
            "tokens": out.get("prompt_eval_count", 0) + out.get("eval_count", 0)}
