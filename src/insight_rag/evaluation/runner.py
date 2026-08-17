"""Eval harness.

Retrieval metrics always run and need no API key - that is the point. They are
the reproducible core of this project. Answer-quality (generation) evaluation
is NOT implemented: `payload["generation"]` is a reserved slot that is always
None, and an API key changes nothing about this harness. See the README's
"What I'd do next", item 6, for what a credible LLM-as-judge layer would need.

The gold set's labels are positional chunk ids, so they are only meaningful
against the exact index they were built from. `run_eval` therefore refuses to
score a gold set whose recorded `built_against_index` does not match the loaded
manifest, rather than silently reporting much lower numbers.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import Config
from ..errors import GoldSetStaleError
from ..retrieval.retriever import Retriever
from ..types import IndexManifest
from .metrics import evaluate_rankings

log = logging.getLogger(__name__)


def load_gold_set(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"gold set not found at {path}. Build it with "
            "`python scripts/build_gold_set.py`."
        )
    return json.loads(path.read_text())


def check_gold_against_index(gold: dict[str, Any], manifest: IndexManifest) -> None:
    """Refuse to score a gold set built against a different index.

    Labels are positional chunk ids (`AAPL-2022::0006`), assigned per document
    at build time. Any rebuild that shifts ordinals - a corpus refresh, a
    changed `min_section_tokens`, a re-chunk - invalidates every label. Without
    this check the metrics simply fall, with no error and no warning, and the
    published numbers become meaningless.
    """
    built = gold.get("built_against_index")
    if not built:
        raise GoldSetStaleError(
            "gold set records no `built_against_index` block, so its chunk-id "
            "labels cannot be verified against the loaded index"
        )

    mismatches = [
        f"{key} (gold {built[key]!r} != index {actual!r})"
        for key, actual in (
            ("corpus_fingerprint", manifest.corpus_fingerprint),
            ("num_chunks", manifest.num_chunks),
            ("num_docs", manifest.num_docs),
            ("embedding_model", manifest.embedding_model),
        )
        if key in built and built[key] != actual
    ]
    if mismatches:
        raise GoldSetStaleError(
            "gold set was built against a different index: " + "; ".join(mismatches)
        )


def run_retrieval_eval(
    retriever: Retriever,
    gold: dict[str, Any],
    ks: tuple[int, ...] = (1, 3, 5, 10),
    bootstrap_samples: int = 1000,
    use_mmr: bool | None = None,
    use_hybrid: bool | None = None,
) -> dict[str, Any]:
    """Rank every question once at max(ks), then score at each k."""
    max_k = max(ks)
    rankings: dict[str, list[str]] = {}
    relevance: dict[str, set[str]] = {}
    latencies: list[float] = []
    # Top-1 score for EVERY question, answerable or not. Recording only the
    # unanswerable half made the README's refusal table unreproducible: the
    # answerable range it reports had no producer anywhere in the codebase.
    score_probe: list[dict[str, Any]] = []

    for q in gold["questions"]:
        started = time.perf_counter()
        hits = retriever.retrieve(
            q["question"], top_k=max_k, use_mmr=use_mmr, use_hybrid=use_hybrid
        )
        latencies.append((time.perf_counter() - started) * 1000)

        rankings[q["id"]] = [h.chunk.chunk_id for h in hits]
        relevance[q["id"]] = set(q["relevant_chunk_ids"])

        score_probe.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answerable": bool(q["answerable"]),
                "top_score": round(hits[0].score, 4) if hits else 0.0,
                "top_chunk": hits[0].chunk.chunk_id if hits else None,
            }
        )

    metrics = evaluate_rankings(rankings, relevance, ks, bootstrap_samples)

    latencies_sorted = sorted(latencies)
    return {
        "metrics": metrics,
        "rankings": rankings,
        "latency_ms": {
            "p50": round(latencies_sorted[len(latencies_sorted) // 2], 1),
            "p95": round(latencies_sorted[int(len(latencies_sorted) * 0.95)], 1),
            "mean": round(sum(latencies) / len(latencies), 1),
        },
        "score_probe": score_probe,
        "score_range": score_ranges(score_probe),
        "n_answerable": sum(1 for q in gold["questions"] if q["answerable"]),
        "n_unanswerable": sum(1 for q in gold["questions"] if not q["answerable"]),
    }


def score_ranges(score_probe: list[dict[str, Any]]) -> dict[str, Any]:
    """min/max top-1 score for answerable vs unanswerable questions.

    This is the table the README's "Refusal behaviour" section reports, and the
    evidence for `retrieval.min_score` defaulting to None: the two ranges
    overlap, so no single threshold separates them.
    """
    out: dict[str, Any] = {}
    for label, answerable in (("answerable", True), ("unanswerable", False)):
        scores = [p["top_score"] for p in score_probe if p["answerable"] is answerable]
        out[label] = {
            "n": len(scores),
            "min": round(min(scores), 4) if scores else None,
            "max": round(max(scores), 4) if scores else None,
        }
    return out


def compare_configurations(
    retriever: Retriever, gold: dict[str, Any], ks: tuple[int, ...], samples: int
) -> dict[str, Any]:
    """Ablation across retrieval strategies, on the same gold set and the same index.

    This table is the most portfolio-valuable artifact in the repo - it shows
    the default was measured rather than assumed.

    Hybrid rows appear only when the retriever was built with a lexical index. Reporting a
    "hybrid" row that silently fell back to dense would be worse than omitting it: the number
    would look like evidence while measuring nothing.
    """
    configurations = {
        "dense": run_retrieval_eval(retriever, gold, ks, samples, use_mmr=False, use_hybrid=False)[
            "metrics"
        ],
        "mmr": run_retrieval_eval(retriever, gold, ks, samples, use_mmr=True, use_hybrid=False)[
            "metrics"
        ],
    }

    if retriever.bm25_index is not None:
        configurations["hybrid"] = run_retrieval_eval(
            retriever, gold, ks, samples, use_mmr=False, use_hybrid=True
        )["metrics"]
        configurations["hybrid+mmr"] = run_retrieval_eval(
            retriever, gold, ks, samples, use_mmr=True, use_hybrid=True
        )["metrics"]

    return configurations


def format_markdown(result: dict[str, Any], ks: tuple[int, ...]) -> str:
    """Render the headline table shown on stdout and pasted into the README.

    Accepts either a raw metrics dict, the output of run_retrieval_eval, or the
    full run_eval payload, so callers do not have to know which they hold.
    """
    m = result.get("retrieval") or result.get("metrics") or result
    lines = [
        "| Metric | " + " | ".join(f"k={k}" for k in ks) + " |",
        "|---" * (len(ks) + 1) + "|",
    ]
    for name, label in (
        ("recall", "Recall@k (hit rate)"),
        ("mrr", "MRR@k"),
        ("ndcg", "nDCG@k"),
        ("precision", "Precision@k"),
        ("coverage_recall", "CoverageRecall@k"),
    ):
        cells = []
        for k in ks:
            entry = m[f"{name}@{k}"]
            lo, hi = entry["ci95"]
            cells.append(f"{entry['mean']:.3f} [{lo:.2f}-{hi:.2f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_eval(
    cfg: Config,
    retriever: Retriever,
    manifest: IndexManifest | None = None,
    compare: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    gold_path = Path(cfg.eval.gold_set)
    if not gold_path.is_absolute():
        from ..config import REPO_ROOT

        gold_path = REPO_ROOT / gold_path
    gold = load_gold_set(gold_path)

    if manifest is not None:
        check_gold_against_index(gold, manifest)
    else:
        log.warning(
            "eval.unverified_gold_set - no index manifest supplied, so the gold "
            "set's chunk-id labels could not be checked against the index"
        )

    ks = tuple(cfg.eval.ks)
    started = time.perf_counter()
    result = run_retrieval_eval(retriever, gold, ks, cfg.eval.bootstrap_samples)

    payload: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "gold_set": {
            "path": str(gold_path.name),
            "total": len(gold["questions"]),
            "answerable": result["n_answerable"],
            "unanswerable": result["n_unanswerable"],
            "provenance": gold.get("provenance", ""),
            "built_against_index": gold.get("built_against_index", {}),
        },
        "index": {
            "corpus_fingerprint": manifest.corpus_fingerprint if manifest else None,
            "num_docs": manifest.num_docs if manifest else None,
            "num_chunks": manifest.num_chunks if manifest else None,
            "created_at": manifest.created_at if manifest else None,
        },
        "config": {
            "embedding_model": cfg.embedding.model_id
            if cfg.embedding.provider != "fake"
            else "fake-hash-384",
            "chunk_size_tokens": cfg.chunking.size_tokens,
            "chunk_overlap_tokens": cfg.chunking.overlap_tokens,
            "top_k": cfg.retrieval.top_k,
            "fetch_k": cfg.retrieval.fetch_k,
            "mmr_lambda": cfg.retrieval.mmr_lambda,
            "use_mmr": cfg.retrieval.use_mmr,
        },
        "retrieval": result["metrics"],
        "latency_ms": result["latency_ms"],
        "score_probe": result["score_probe"],
        "score_range": result["score_range"],
        # Reserved slot: answer-quality evaluation is not implemented. See the
        # module docstring.
        "generation": None,
        "eval_seconds": round(time.perf_counter() - started, 2),
    }

    if compare:
        payload["ablation"] = compare_configurations(
            retriever, gold, ks, cfg.eval.bootstrap_samples
        )

    if write:
        from ..config import REPO_ROOT

        results_dir = Path(cfg.eval.results_dir)
        if not results_dir.is_absolute():
            results_dir = REPO_ROOT / results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        # One stable reference run, overwritten in place. A timestamped file per
        # invocation piles up near-identical committed artifacts; the run's own
        # timestamp, index fingerprint and config are inside the payload.
        out = results_dir / "latest.json"
        out.write_text(json.dumps(payload, indent=2) + "\n")
        payload["_written_to"] = str(out)
        log.info("eval.write path=%s", out)

    return payload
