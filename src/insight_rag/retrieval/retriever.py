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
from .bm25 import BM25Index, reciprocal_rank_fusion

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
        bm25_index: BM25Index | None = None,
        use_hybrid: bool = False,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.mmr_lambda = mmr_lambda
        self.use_mmr = use_mmr
        self.min_score = min_score
        self.bm25_index = bm25_index
        # Hybrid is opt-in and silently impossible without a lexical index, so the flag is
        # reconciled here rather than failing later inside a request.
        self.use_hybrid = use_hybrid and bm25_index is not None

    @classmethod
    def with_hybrid(cls, embedder: Embedder, store: NumpyVectorStore, **kwargs) -> Retriever:
        """Build a retriever with a BM25 index derived from the store's own chunks.

        Constructing the lexical index from the same chunks the vectors were built from is what
        keeps the two retrievers describing the same corpus. Building it from the source documents
        instead would let chunk boundaries drift apart, and a fused ranking over two different
        segmentations returns ids that do not exist on one side.
        """
        index = BM25Index.build(
            [c.chunk_id for c in store.chunks], [c.text for c in store.chunks]
        )
        return cls(embedder, store, bm25_index=index, use_hybrid=True, **kwargs)

    def _fuse_with_lexical(self, question: str, dense_hits: list, fetch: int) -> list:
        """Re-order dense candidates by fusing them with a BM25 ranking.

        The fused set is the union of both retrievers, not the intersection. Intersecting would
        discard exactly the results hybrid retrieval exists to recover: the passage BM25 found
        because it contains the literal term, which the embedding ranked nowhere near the top.

        Returns the same ``(chunk, score)`` shape the dense path produces, so MMR and the source
        filter downstream neither know nor care that fusion happened.
        """
        lexical = self.bm25_index.search(question, fetch)
        if not lexical:
            # No lexical match at all — the query is pure paraphrase. Dense order stands.
            return dense_hits

        dense_ids = [chunk.chunk_id for chunk, _ in dense_hits]
        lexical_ids = [doc_id for doc_id, _ in lexical]

        fused = reciprocal_rank_fusion([dense_ids, lexical_ids], fetch)

        by_id = {chunk.chunk_id: (chunk, score) for chunk, score in dense_hits}
        chunks_by_id = {c.chunk_id: c for c in self.store.chunks}
        dense_rank = {cid: i for i, cid in enumerate(dense_ids)}
        lexical_rank = {cid: i for i, cid in enumerate(lexical_ids)}

        ordered = []
        for chunk_id, fused_score in fused:
            if chunk_id in by_id:
                chunk, _ = by_id[chunk_id]
            else:
                # Lexical-only hit: it never appeared in the dense candidates, which is precisely
                # the case hybrid retrieval is for. The dense score is meaningless for it, and the
                # fused score is what ranks it, so no cosine value is invented here.
                chunk = chunks_by_id.get(chunk_id)
                if chunk is None:
                    continue
            ordered.append((chunk, fused_score))
            log.debug(
                "fuse chunk=%s dense_rank=%s lexical_rank=%s fused=%.5f",
                chunk_id,
                dense_rank.get(chunk_id),
                lexical_rank.get(chunk_id),
                fused_score,
            )

        return ordered

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        use_mmr: bool | None = None,
        source_filter: list[str] | None = None,
        use_hybrid: bool | None = None,
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        k = top_k or self.top_k
        want_mmr = self.use_mmr if use_mmr is None else use_mmr
        want_hybrid = (self.use_hybrid if use_hybrid is None else use_hybrid) and (
            self.bm25_index is not None
        )

        query_vec = self.embedder.embed_query(question)

        # Over-fetch, then narrow: MMR needs candidates to diversify among, and
        # a source filter needs headroom to survive.
        fetch = max(self.fetch_k, k * 5) if (want_mmr or source_filter or want_hybrid) else k
        hits = self.store.search(query_vec, fetch)

        if want_hybrid:
            hits = self._fuse_with_lexical(question, hits, fetch)

        if source_filter:
            allowed = {s.upper() for s in source_filter}
            hits = [(c, s) for c, s in hits if c.ticker.upper() in allowed]

        # min_score is a cosine threshold. Fused RRF scores are ~1/60 by construction and live on
        # an entirely different scale, so applying the same threshold after fusion would discard
        # every result. Skipped rather than rescaled: an RRF score has no meaningful absolute
        # interpretation to threshold on in the first place.
        if self.min_score is not None and not want_hybrid:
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
                        retriever="hybrid+mmr" if want_hybrid else "mmr",
                        debug={
                            "score": float(score),
                            "mmr_penalty": float(penalty),
                            "hybrid": want_hybrid,
                        },
                    )
                )
        else:
            for rank, (chunk, score) in enumerate(hits[:k]):
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=float(score),
                        rank=rank,
                        retriever="hybrid" if want_hybrid else "dense",
                        debug={"dense": float(score), "hybrid": want_hybrid},
                    )
                )

        took_ms = (time.perf_counter() - started) * 1000
        log.info(
            "retrieve.complete k=%d fetch_k=%d mmr=%s hybrid=%s top_score=%.4f ms=%.1f",
            k,
            fetch,
            want_mmr,
            want_hybrid,
            results[0].score if results else 0.0,
            took_ms,
        )
        return results
