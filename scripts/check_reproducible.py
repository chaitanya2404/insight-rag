#!/usr/bin/env python3
"""Verify the two reproducibility claims the README makes.

    1. Rebuilding the index from the same corpus produces a bit-identical
       vector matrix (sha256 of vectors.npy).
    2. Repeated eval runs return identical metrics.

    python scripts/check_reproducible.py            # 1 rebuild + 3 eval runs
    python scripts/check_reproducible.py --eval-runs 2 --skip-rebuild

Exits non-zero if either claim fails, so it can be wired into CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insight_rag.config import load_config  # noqa: E402
from insight_rag.indexing.numpy_store import VECTORS_FILE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--skip-rebuild", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    failures: list[str] = []
    vectors = cfg.index_dir / VECTORS_FILE

    if not args.skip_rebuild:
        from insight_rag.indexing.pipeline import build_index

        before = sha256(vectors)
        build_index(cfg, show_progress=False)
        after = sha256(vectors)
        print(f"index rebuild   before {before[:16]}  after {after[:16]}")
        if before != after:
            failures.append("vectors.npy changed across a rebuild of the same corpus")

    from insight_rag.evaluation.runner import run_eval
    from insight_rag.indexing.pipeline import load_index, make_embedder
    from insight_rag.retrieval.retriever import Retriever

    store, manifest = load_index(cfg)
    retriever = Retriever(
        make_embedder(cfg),
        store,
        top_k=cfg.retrieval.top_k,
        fetch_k=cfg.retrieval.fetch_k,
        mmr_lambda=cfg.retrieval.mmr_lambda,
        use_mmr=cfg.retrieval.use_mmr,
        min_score=cfg.retrieval.min_score,
    )

    digests: list[str] = []
    for run in range(args.eval_runs):
        payload = run_eval(cfg, retriever, manifest=manifest, write=False)
        blob = json.dumps(payload["retrieval"], sort_keys=True)
        digests.append(hashlib.sha256(blob.encode()).hexdigest())
        print(f"eval run {run + 1}      metrics sha256 {digests[-1][:16]}")
    if len(set(digests)) != 1:
        failures.append(f"{len(set(digests))} distinct metric sets across eval runs")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  " + f, file=sys.stderr)
        return 1
    print("\nOK: index rebuild is bit-identical and eval metrics are stable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
