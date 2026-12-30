"""Local embedding model (free, runs on CPU).

bge-small-en-v1.5: 384 dimensions. bge models are trained with an instruction
prefix on the QUERY side only; passages are embedded as-is. Vectors are
L2-normalised, so cosine similarity = dot product.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cpu")


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


MAX_TOKENS = 512    # the model reads at most this many tokens; the rest is dropped


def count_tokens(text: str) -> int:
    """Tokens the embedding model would see, special tokens included."""
    return len(_tokenizer()(text, add_special_tokens=True, verbose=False)["input_ids"])


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return _model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=False)


def embed_query(text: str) -> np.ndarray:
    return _model().encode([QUERY_PREFIX + text], normalize_embeddings=True,
                           show_progress_bar=False)[0]
