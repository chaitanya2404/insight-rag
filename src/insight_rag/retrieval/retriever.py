"""Dense retrieval with optional MMR diversification.

The classic failure this fixes: the top 5 chunks are five near-copies of the
same paragraph, because 10-Ks restate the same fact in MD&A (Item 7) and again
in the financial-statement notes (Item 8), and because 20%-overlap windows make
adjacent chunks share text by construction. MMR trades a little relevance for
coverage so the answer sees five *different* pieces of evidence.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from ..embedding.base import Embedder
from ..indexing.numpy_store import NumpyVectorStore
from ..types import RetrievedChunk

log = logging.getLogger(__name__)


def mmr_select(
    candidate_vecs: np.ndarray,
    candidate_scores: np.ndarray,
    k: int,
    lambda_mult: float = 0.6,
) -> list[tuple[int, float]]:
    """Maximal Marginal Relevance.

    Greedily picks the candidate maximising
        lambda * sim(q, d) - (1 - lambda) * max_{s in selected} sim(d, s)

    `sim(q, d)` arrives as `candidate_scores` (the store already computed it),
    so the query vector is deliberately not a parameter - taking one would
    imply a similarity computation that does not happen here.

    lambda = 1.0 reduces exactly to relevance ordering; lower values penalise
    candidates that duplicate something already chosen.

    Returns (candidate_index, mmr_penalty) pairs in selection order.
    """
    n = len(candidate_scores)
    if n == 0 or k <= 0:
        return []
    k = min(k, n)

    selected: list[tuple[int, float]] = []
    remaining = list(range(n))

    # Vectors are normalised, so this is a cosine similarity matrix.
    sim_matrix = candidate_vecs @ candidate_vecs.T

    first = int(np.argmax(candidate_scores))
    selected.append((first, 0.0))
    remaining.remove(first)

    while len(selected) < k and remaining:
        chosen_idx = [i for i, _ in selected]
        best_i, best_score, best_penalty = None, -np.inf, 0.0
        for i in remaining:
            redundancy = float(np.max(sim_matrix[i, chosen_idx]))
            score = lambda_mult * float(candidate_scores[i]) - (1 - lambda_mult) * redundancy
            if score > best_score:
                best_i, best_score, best_penalty = i, score, redundancy
        assert best_i is not None
        selected.append((best_i, best_penalty))
        remaining.remove(best_i)

    return selected


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: NumpyVectorStore,
        top_k: int = 5,
        fetch_k: int = 25,
        mmr_lambda: float = 0.6,
        use_mmr: bool = True,
        min_score: float | None = None,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.mmr_lambda = mmr_lambda
        self.use_mmr = use_mmr
        self.min_score = min_score

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        use_mmr: bool | None = None,
        source_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        k = top_k or self.top_k
        want_mmr = self.use_mmr if use_mmr is None else use_mmr

        query_vec = self.embedder.embed_query(question)

        # Over-fetch, then narrow: MMR needs candidates to diversify among, and
        # a source filter needs headroom to survive.
        fetch = max(self.fetch_k, k * 5) if (want_mmr or source_filter) else k
        hits = self.store.search(query_vec, fetch)

        if source_filter:
            allowed = {s.upper() for s in source_filter}
            hits = [(c, s) for c, s in hits if c.ticker.upper() in allowed]

        if self.min_score is not None:
            hits = [(c, s) for c, s in hits if s >= self.min_score]

        if not hits:
            log.info("retrieve.empty question_chars=%d", len(question))
            return []

        results: list[RetrievedChunk] = []
        if want_mmr and len(hits) > 1:
            chunk_ids = [c.chunk_id for c, _ in hits]
            id_to_row = {c.chunk_id: i for i, c in enumerate(self.store.chunks)}
            rows = [id_to_row[cid] for cid in chunk_ids]
            cand_vecs = self.store.vectors[rows]
            cand_scores = np.array([s for _, s in hits], dtype=np.float32)

            for rank, (idx, penalty) in enumerate(
                mmr_select(cand_vecs, cand_scores, k, self.mmr_lambda)
            ):
                chunk, score = hits[idx]
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=float(score),
                        rank=rank,
                        retriever="mmr",
                        debug={"dense": float(score), "mmr_penalty": float(penalty)},
                    )
                )
        else:
            for rank, (chunk, score) in enumerate(hits[:k]):
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=float(score),
                        rank=rank,
                        retriever="dense",
                        debug={"dense": float(score)},
                    )
                )

        took_ms = (time.perf_counter() - started) * 1000
        log.info(
            "retrieve.complete k=%d fetch_k=%d mmr=%s top_score=%.4f ms=%.1f",
            k,
            fetch,
            want_mmr,
            results[0].score if results else 0.0,
            took_ms,
        )
        return results
