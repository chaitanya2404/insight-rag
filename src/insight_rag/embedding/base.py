"""The Embedder seam.

Everything downstream depends on this Protocol, not on sentence_transformers.
That is what makes the FakeEmbedder swap possible (deterministic tests, zero
downloads) and what would make a hosted embedder a purely additive change.

Invariant asserted at every boundary: vectors are L2-normalised float32, so
cosine similarity == dot product everywhere downstream.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return shape (len(texts), dim), float32, L2-normalised."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return shape (dim,), float32, L2-normalised."""
        ...


def assert_normalized(vectors: np.ndarray, tol: float = 1e-3) -> None:
    """Fail loudly if an embedder returns un-normalised vectors."""
    if vectors.size == 0:
        return
    norms = np.linalg.norm(vectors, axis=-1)
    if not np.allclose(norms, 1.0, atol=tol):
        raise ValueError(
            f"vectors are not L2-normalised: norms range "
            f"[{norms.min():.4f}, {norms.max():.4f}]"
        )
