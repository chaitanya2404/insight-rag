"""Brute-force cosine vector store over a normalised float32 matrix.

Why not FAISS or Chroma, on purpose:

* At this scale it buys nothing. 5,780 chunks x 384 dims is 8.9 MB, and the
  whole search - `matrix @ query` plus argpartition - has a p50 of 0.035 ms.
  It is ~1.0 ms even at N=50,000. Re-run it with
  `python scripts/bench_store.py` (which also benchmarks faiss and reports
  top-k agreement, if faiss happens to be importable).
* faiss-cpu 1.15.0 reproducibly SIGSEGVs inside `index.search()` on macOS
  arm64 once torch has run in the same process - an OpenMP runtime conflict.
  A portfolio project that segfaults on the reviewer's laptop is worse than no
  project. (`faiss.omp_set_num_threads(1)` fixes it; `KMP_DUPLICATE_LIB_OK`
  does not.)
* An ANN index adds a native dependency, an approximation error, and a crash
  mode, to solve a problem that does not exist here.

Brute force is O(N*d) per query and stops being reasonable somewhere around
10^6 chunks. That threshold is the documented trigger for revisiting this.

Persistence is vectors.npy + chunks.jsonl + manifest.json - never pickle.
Inspectable, diffable, and safe to load across Python versions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..errors import IndexNotFoundError, RetrievalError
from ..types import Chunk, EmbeddedChunk, IndexManifest

log = logging.getLogger(__name__)

WARN_ABOVE_CHUNKS = 200_000

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


class NumpyVectorStore:
    """Row i of `vectors` corresponds to `chunks[i]`. That coupling is the one
    real footgun here, so it is asserted on every load."""

    def __init__(self, vectors: np.ndarray, chunks: list[Chunk]):
        if vectors.shape[0] != len(chunks):
            raise RetrievalError(
                f"index corrupt: {vectors.shape[0]} vectors but {len(chunks)} chunks"
            )
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        self.vectors = vectors
        self.chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}

        if len(chunks) > WARN_ABOVE_CHUNKS:
            log.warning(
                "index.large chunks=%d - brute-force search is O(N*d); "
                "consider an ANN index above ~1e6 chunks",
                len(chunks),
            )

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def from_embedded(cls, items: list[EmbeddedChunk]) -> NumpyVectorStore:
        if not items:
            return cls(np.zeros((0, 0), dtype=np.float32), [])
        vectors = np.vstack([i.vector for i in items]).astype(np.float32)
        return cls(vectors, [i.chunk for i in items])

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    # ------------------------------------------------------------------ #

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Top-k by cosine similarity.

        Vectors are L2-normalised, so cosine == dot product and the whole
        search is one matrix-vector multiply. argpartition gets the top-k
        without fully sorting N.
        """
        if len(self.chunks) == 0:
            return []
        if k <= 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise RetrievalError(
                f"query dim {q.shape[0]} != index dim {self.vectors.shape[1]}. "
                "The index was probably built with a different embedding model; "
                "rebuild with `insight-rag ingest --rebuild`."
            )

        scores = self.vectors @ q
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top]

    # ------------------------------------------------------------------ #

    def save(self, path: Path, manifest: IndexManifest) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / VECTORS_FILE, self.vectors)
        with (path / CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        (path / MANIFEST_FILE).write_text(json.dumps(asdict(manifest), indent=2))
        log.info(
            "index.write path=%s chunks=%d bytes=%d",
            path,
            len(self.chunks),
            self.vectors.nbytes,
        )

    @classmethod
    def load(cls, path: Path) -> tuple[NumpyVectorStore, IndexManifest]:
        path = Path(path)
        vec_path, chunk_path, man_path = (
            path / VECTORS_FILE,
            path / CHUNKS_FILE,
            path / MANIFEST_FILE,
        )
        if not all(p.exists() for p in (vec_path, chunk_path, man_path)):
            raise IndexNotFoundError(f"no index at {path}")

        vectors = np.load(vec_path)
        chunks = [
            Chunk(**json.loads(line))
            for line in chunk_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        manifest = IndexManifest(**json.loads(man_path.read_text()))

        if manifest.num_chunks != len(chunks):
            raise RetrievalError(
                f"index corrupt: manifest says {manifest.num_chunks} chunks, "
                f"chunks.jsonl has {len(chunks)}"
            )
        return cls(vectors, chunks), manifest
