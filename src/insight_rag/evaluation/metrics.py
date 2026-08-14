"""Retrieval metrics, with exact definitions.

Stated explicitly because "Recall@k" is used for at least two different things
in the RAG literature and the difference matters when relevance is a set.

For a query q with ranked chunk ids r_q and relevant SET G_q:

  Recall@k   1 if r_q[:k] intersects G_q else 0, averaged over queries.
             This is the *hit-rate* form: "did at least one right answer make
             the top k". With |G_q| = 1 it coincides with the textbook recall;
             with |G_q| > 1 it deliberately does not, because a user asking a
             question is served the moment one correct chunk surfaces - they
             do not need all fifteen restatements of Apple's net sales.
             The set-coverage form is reported separately as CoverageRecall@k.

  MRR@k      1 / rank of the first relevant chunk (1-based), 0 if none in top k.

  nDCG@k     DCG/IDCG with binary gain, DCG = sum(rel_i / log2(i+2)).
             IDCG is computed over min(|G_q|, k) ideal hits, so a query with
             many relevant chunks is not penalised for the ones it could not
             fit in k slots.

All are macro-averaged over queries (each query counts once, regardless of how
many relevant chunks it has).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Hit-rate form: did any relevant chunk reach the top k."""
    if not relevant:
        return 0.0
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def coverage_recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Set-coverage form: what fraction of the relevant set reached the top k.

    Reported alongside the hit-rate so the two are never confused. This one is
    bounded above by k/|G| and so is pessimistic by construction when a
    question has more relevant chunks than there are slots.
    """
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for c in top if c in relevant) / len(top)


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for i, chunk_id in enumerate(ranked[:k]):
        if chunk_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 2) for i, cid in enumerate(ranked[:k]) if cid in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------- #


def bootstrap_ci(
    per_query: Sequence[float],
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI over queries.

    On a 20-question gold set, differences of well under 10 points are noise.
    Reporting the interval is what stops a 0.72-vs-0.78 comparison from being
    read as a real improvement.
    """
    values = np.asarray(per_query, dtype=np.float64)
    if values.size == 0:
        return (0.0, 0.0)
    if values.size == 1:
        return (float(values[0]), float(values[0]))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(samples, values.size))
    means = values[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * (1 - confidence) / 2))
    hi = float(np.percentile(means, 100 * (1 - (1 - confidence) / 2)))
    return (lo, hi)


METRIC_FNS = {
    "recall": recall_at_k,
    "coverage_recall": coverage_recall_at_k,
    "precision": precision_at_k,
    "mrr": mrr_at_k,
    "ndcg": ndcg_at_k,
}


def evaluate_rankings(
    rankings: dict[str, Sequence[str]],
    relevance: dict[str, set[str]],
    ks: Sequence[int] = (1, 3, 5, 10),
    bootstrap_samples: int = 1000,
) -> dict[str, dict]:
    """Compute every metric at every k, with per-query values and CIs.

    `rankings` and `relevance` are keyed by question id. Questions whose
    relevant set is empty (the unanswerable ones) are excluded - retrieval
    metrics are undefined for them, and their behaviour is measured by the
    abstention rate instead.
    """
    qids = [q for q in rankings if relevance.get(q)]
    out: dict[str, dict] = {}

    for name, fn in METRIC_FNS.items():
        for k in ks:
            per_query = [fn(rankings[q], relevance[q], k) for q in qids]
            mean = float(np.mean(per_query)) if per_query else 0.0
            lo, hi = bootstrap_ci(per_query, samples=bootstrap_samples)
            out[f"{name}@{k}"] = {
                "mean": round(mean, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "n": len(per_query),
            }
    return out
