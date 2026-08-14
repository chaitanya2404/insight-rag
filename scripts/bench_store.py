#!/usr/bin/env python3
"""Benchmark the brute-force numpy store, and compare it to FAISS if present.

This exists because the README's "why not FAISS" argument quotes numbers, and a
quoted number with no way to re-run it is an assertion, not a measurement.

    python scripts/bench_store.py                 # real index + synthetic scales
    python scripts/bench_store.py --with-encoder  # also time the query encoder
    python scripts/bench_store.py --scales 2000,10000,50000

faiss-cpu is deliberately NOT a dependency of this project (it SIGSEGVs inside
search() on macOS arm64 once torch has run in the same process). If it happens
to be importable the script benchmarks it and reports top-k agreement;
otherwise it says so and benchmarks numpy alone.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insight_rag.config import load_config  # noqa: E402
from insight_rag.indexing.numpy_store import NumpyVectorStore  # noqa: E402

RUNS = 50
TOP_K = 10


def _p50(samples: list[float]) -> float:
    return statistics.median(samples)


def _time(fn, runs: int = RUNS) -> tuple[float, float]:
    fn()  # warm
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return _p50(samples), samples[int(len(samples) * 0.95)]


def bench_matrix(vectors: np.ndarray, label: str) -> None:
    n, dim = vectors.shape
    rng = np.random.default_rng(0)
    q = rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    def matmul_only() -> None:
        vectors @ q

    def matmul_and_topk() -> None:
        scores = vectors @ q
        top = np.argpartition(-scores, TOP_K - 1)[:TOP_K]
        top[np.argsort(-scores[top])]

    mm_p50, _ = _time(matmul_only)
    full_p50, full_p95 = _time(matmul_and_topk)
    print(
        f"{label:<22} N={n:<7,} dim={dim:<4} {vectors.nbytes / 1e6:5.2f} MB  "
        f"matmul p50 {mm_p50:.3f} ms   matmul+top-{TOP_K} p50 {full_p50:.3f} ms "
        f"(p95 {full_p95:.3f} ms)"
    )

    try:
        import faiss  # type: ignore
    except ImportError:
        return

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    query = q.reshape(1, -1)

    def faiss_search() -> None:
        index.search(query, TOP_K)

    f_p50, _ = _time(faiss_search)
    _, faiss_ids = index.search(query, TOP_K)
    scores = vectors @ q
    numpy_ids = np.argsort(-scores)[:TOP_K]
    agreement = len(set(faiss_ids[0]) & set(numpy_ids)) / TOP_K
    print(
        f"{'  faiss IndexFlatIP':<22} p50 {f_p50:.3f} ms   "
        f"top-{TOP_K} agreement with numpy {agreement:.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", default="2000,10000,50000")
    parser.add_argument(
        "--with-encoder",
        action="store_true",
        help="also time SentenceTransformer.embed_query (loads the model)",
    )
    args = parser.parse_args()

    try:
        import faiss  # noqa: F401

        print("faiss: importable, included in the comparison below")
    except ImportError:
        print(
            "faiss: not installed (deliberate - see numpy_store.py); "
            "benchmarking numpy alone"
        )

    cfg = load_config()
    try:
        store, manifest = NumpyVectorStore.load(cfg.index_dir)
    except Exception as exc:
        print(f"no built index ({type(exc).__name__}); skipping the real-index row")
    else:
        bench_matrix(store.vectors, "real index")
        if args.with_encoder:
            from insight_rag.indexing.pipeline import make_embedder

            embedder = make_embedder(cfg)
            p50, p95 = _time(lambda: embedder.embed_query("single source supplier risk"), 20)
            print(
                f"{'query encoder':<22} {manifest.embedding_model}  "
                f"embed_query p50 {p50:.3f} ms (p95 {p95:.3f} ms)"
            )
            print(
                "  -> end-to-end retrieval latency is dominated by the encoder, "
                "not by the cosine scan; an ANN index would not touch it."
            )

    dim = 384
    rng = np.random.default_rng(1)
    for scale in (int(s) for s in args.scales.split(",") if s.strip()):
        vecs = rng.standard_normal((scale, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        bench_matrix(vecs, "synthetic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
