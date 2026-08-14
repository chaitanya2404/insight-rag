"""Local sentence-transformers embedder.

Runs on CPU with no API key and no GPU - this is what makes the retrieval and
evaluation half of the project reproducible by anyone who clones the repo.

The import of sentence_transformers is deferred into __init__ so that importing
this module (and therefore the package) does not pull in torch. That keeps
`insight-rag doctor` fast and lets the fake-embedder path work in an
environment where torch is not installed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..errors import EmbeddingError
from .base import Embedder, assert_normalized

log = logging.getLogger(__name__)

# Verified max_seq_length per model. Chunk size must not exceed this or the
# encoder silently truncates and the chunk tail becomes unretrievable.
KNOWN_MAX_SEQ = {
    "sentence-transformers/all-MiniLM-L6-v2": 256,
    "BAAI/bge-small-en-v1.5": 512,
}


class SentenceTransformerEmbedder(Embedder):
    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "auto",
        batch_size: int = 64,
        normalize: bool = True,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Run `pip install -r requirements.txt`, or use --embedder fake."
            ) from exc

        self._model_id = model_id
        self._batch_size = batch_size
        self._normalize = normalize
        try:
            self._model: Any = SentenceTransformer(
                model_id, device=None if device == "auto" else device
            )
        except Exception as exc:
            raise EmbeddingError(f"could not load embedding model {model_id!r}: {exc}") from exc

        # sentence-transformers 5.x renamed this; support both so the pin can
        # move without an edit here.
        get_dim = (
            getattr(self._model, "get_embedding_dimension", None)
            or self._model.get_sentence_embedding_dimension
        )
        self._dim = int(get_dim())
        self.max_seq_length = int(getattr(self._model, "max_seq_length", 0))
        log.info(
            "embedder.loaded model=%s dim=%d max_seq_length=%d",
            model_id,
            self._dim,
            self.max_seq_length,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def tokenizer(self) -> Any:
        """The model's own tokenizer, used for exact chunk-length enforcement."""
        return self._model.tokenizer

    def embed_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        ).astype(np.float32)
        if self._normalize:
            assert_normalized(vectors)
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]
