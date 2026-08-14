"""Deterministic hash-based embedder.

Exists so the entire pipeline - ingest, index, search, eval, the FastAPI app -
runs with zero downloads, zero GPU, and zero network. Unit tests use it; so
does `--embedder fake` for a smoke-test demo on a machine that has never seen
a HuggingFace cache.

It is NOT semantic. Similar text does not get similar vectors, except that
identical text always gets an identical vector. Quality claims live in the
eval command, never in a test that uses this class.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from .base import Embedder


class FakeEmbedder(Embedder):
    def __init__(self, dim: int = 384):
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"fake-hash-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _one(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed % (2**32))
        vec = rng.standard_normal(self._dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)
