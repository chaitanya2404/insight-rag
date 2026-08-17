"""Command line interface.

Argument parsing and error->exit-code mapping only. Zero business logic, so
every layer below stays unit-testable without spawning a subprocess.

Exit codes:  0 ok · 2 usage/config · 3 missing credential · 4 index missing or
stale · 5 corpus empty.

stdout carries only command output, so `insight-rag search q --json | jq` works;
logs and progress go to stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from .config import Config, load_config
from .errors import InsightRagError

log = logging.getLogger("insight_rag")


def _setup_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logging.basicConfig(
        level=level, format="%(levelname)s %(name)s %(message)s", stream=sys.stderr
    )
    for noisy in ("httpx", "sentence_transformers", "transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_retriever(cfg: Config, top_k: int | None = None):
    from .indexing.pipeline import load_index, make_embedder
    from .retrieval.bm25 import BM25Index
    from .retrieval.retriever import Retriever

    store, manifest = load_index(cfg)
    embedder = make_embedder(cfg)

    # The lexical index is built from the store's own chunks, so both retrievers describe exactly
    # the same corpus. It costs a fraction of a second over 5,780 chunks and needs no model, so
    # it is always constructed; whether it is *used* stays a per-call decision.
    bm25 = BM25Index.build([c.chunk_id for c in store.chunks], [c.text for c in store.chunks])

    return (
        Retriever(
            embedder,
            store,
            top_k=top_k or cfg.retrieval.top_k,
            fetch_k=cfg.retrieval.fetch_k,
            mmr_lambda=cfg.retrieval.mmr_lambda,
            use_mmr=cfg.retrieval.use_mmr,
            min_score=cfg.retrieval.min_score,
            bm25_index=bm25,
            use_hybrid=getattr(cfg.retrieval, "use_hybrid", False),
        ),
        manifest,
    )


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


def cmd_doctor(args: argparse.Namespace, cfg: Config) -> int:
    from .config import REPO_ROOT

    print(f"python                {sys.version.split()[0]}")
    print(f"repo                  {REPO_ROOT}")

    raw = cfg.raw_dir
    filings = len(list(raw.glob("*.html"))) if raw.exists() else 0
    print(f"corpus                {filings} filings in {raw}")
    if filings == 0:
        print("                      ! run `python scripts/fetch_corpus.py` first")

    try:
        from .indexing.numpy_store import NumpyVectorStore

        _, manifest = NumpyVectorStore.load(cfg.index_dir)
        print(
            f"index                 {manifest.num_chunks} chunks from "
            f"{manifest.num_docs} docs, model={manifest.embedding_model}, "
            f"built {manifest.created_at}"
        )
    except Exception as exc:
        print(f"index                 MISSING ({type(exc).__name__}) - run `insight-rag ingest`")

    for dep in ("numpy", "sentence_transformers", "anthropic", "fastapi"):
        try:
            __import__(dep)
            print(f"dep {dep:<21} ok")
        except ImportError:
            print(f"dep {dep:<21} MISSING")

    enabled = cfg.generation_enabled()
    print(f"ANTHROPIC_API_KEY     {'set' if enabled else 'MISSING (generation disabled)'}")
    if not enabled:
        print("                      retrieval and eval still work - try `insight-rag search`")
    print(f"embedding.model_id    {cfg.embedding.model_id}")
    print(f"chunking.size_tokens  {cfg.chunking.size_tokens}")
    print(f"retrieval.top_k       {cfg.retrieval.top_k} (use_mmr={cfg.retrieval.use_mmr})")
    return 0


def cmd_ingest(args: argparse.Namespace, cfg: Config) -> int:
    from .indexing.pipeline import build_index

    _, manifest = build_index(cfg, show_progress=not args.quiet)
    print(
        f"Indexed {manifest.num_chunks} chunks from {manifest.num_docs} filings "
        f"in {manifest.build_seconds}s -> {cfg.index_dir}"
    )
    return 0


def cmd_stats(args: argparse.Namespace, cfg: Config) -> int:
    from .indexing.numpy_store import NumpyVectorStore

    store, manifest = NumpyVectorStore.load(cfg.index_dir)
    if args.json:
        from dataclasses import asdict

        print(json.dumps(asdict(manifest), indent=2))
        return 0

    by_company: dict[str, int] = {}
    by_item: dict[str, int] = {}
    for c in store.chunks:
        by_company[c.ticker] = by_company.get(c.ticker, 0) + 1
        by_item[c.item] = by_item.get(c.item, 0) + 1

    print(f"model       {manifest.embedding_model} ({manifest.embedding_dim}d)")
    print(f"chunker     {manifest.chunker} size={manifest.chunk_size_tokens} "
          f"overlap={manifest.chunk_overlap_tokens}")
    print(f"corpus      {manifest.num_docs} filings, {manifest.num_chunks} chunks")
    print(f"fingerprint {manifest.corpus_fingerprint}")
    print(f"created     {manifest.created_at} (build {manifest.build_seconds}s)")
    print("\nchunks by company:")
    for t, n in sorted(by_company.items(), key=lambda kv: -kv[1]):
        print(f"  {t:6s} {n:5d}")
    print("\ntop items:")
    for i, n in sorted(by_item.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  Item {i:4s} {n:5d}")
    return 0


def cmd_search(args: argparse.Namespace, cfg: Config) -> int:
    """Retrieval only. NO API KEY REQUIRED - this is the demo that always works."""
    retriever, _ = _load_retriever(cfg, args.k)
    hits = retriever.retrieve(args.question, top_k=args.k)

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "rank": h.rank,
                        "score": round(h.score, 4),
                        "chunk_id": h.chunk.chunk_id,
                        "locator": h.chunk.locator,
                        "company": h.chunk.company,
                        "source_url": h.chunk.source_url,
                        "text": h.chunk.text,
                    }
                    for h in hits
                ],
                indent=2,
            )
        )
        return 0

    if not hits:
        print("No matches.")
        return 0
    for h in hits:
        print(f"\n[{h.rank + 1}] score={h.score:.4f}  {h.chunk.locator}  ({h.chunk.chunk_id})")
        print(f"    {h.chunk.company} - {h.chunk.item_title}")
        snippet = " ".join(h.chunk.text.split())[:280]
        print(f"    {snippet}...")
    return 0


def cmd_ask(args: argparse.Namespace, cfg: Config) -> int:
    from .generation.answerer import answer_question, require_credentials

    require_credentials()  # fail fast with exit 3 before loading the model

    retriever, _ = _load_retriever(cfg, args.k)
    hits = retriever.retrieve(args.question, top_k=args.k)
    answer = answer_question(
        args.question,
        hits,
        model=cfg.generation.model,
        max_tokens=cfg.generation.max_tokens,
        effort=cfg.generation.effort,
    )

    if args.json:
        print(json.dumps(_answer_to_dict(answer), indent=2))
        return 0

    print(f"\n{answer.text}\n")
    if not answer.sufficient_context:
        print("[insufficient context - the answer above is partial or a refusal]\n")
    if answer.citations:
        print("Citations:")
        for c in answer.citations:
            mark = "ok" if c.verified else "UNVERIFIED"
            print(f"  [{mark}] {c.locator or c.chunk_id} (match={c.match_score})")
            print(f"      \"{c.quote[:160]}\"")
    if answer.groundedness:
        g = answer.groundedness
        print(
            f"\ngroundedness: {g.status} "
            f"(quote_match_rate={g.quote_match_rate}, "
            f"uncited_sentences={g.uncited_sentence_ratio})"
        )
    cost = answer.usage.cost_usd(
        cfg.generation.input_price_per_mtok, cfg.generation.output_price_per_mtok
    )
    print(
        f"tokens: in={answer.usage.input_tokens} out={answer.usage.output_tokens} "
        f"cost=${cost:.4f} latency={answer.latency_ms}ms"
    )
    return 0


def _answer_to_dict(answer: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return {
        "question": answer.question,
        "answer": answer.text,
        "sufficient_context": answer.sufficient_context,
        "citations": [asdict(c) for c in answer.citations],
        "groundedness": asdict(answer.groundedness) if answer.groundedness else None,
        "retrieved": [
            {
                "chunk_id": rc.chunk.chunk_id,
                "score": round(rc.score, 4),
                "locator": rc.chunk.locator,
            }
            for rc in answer.contexts
        ],
        "model": answer.model,
        "usage": asdict(answer.usage),
        "latency_ms": answer.latency_ms,
    }


def cmd_eval(args: argparse.Namespace, cfg: Config) -> int:
    from .evaluation.runner import format_markdown, run_eval

    # The manifest is not decoration: run_eval refuses to score a gold set whose
    # labels came from a different index build.
    retriever, manifest = _load_retriever(cfg)
    result = run_eval(
        cfg, retriever, manifest=manifest, compare=args.compare, write=not args.no_write
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    gs = result["gold_set"]
    print(
        f"\nGold set: {gs['total']} questions "
        f"({gs['answerable']} answerable, {gs['unanswerable']} unanswerable)"
    )
    print(f"Config:   {result['config']['embedding_model']}, "
          f"chunk={result['config']['chunk_size_tokens']}tok, "
          f"use_mmr={result['config']['use_mmr']}\n")
    print(format_markdown(result, tuple(cfg.eval.ks)))
    print(f"\nlatency: p50={result['latency_ms']['p50']}ms p95={result['latency_ms']['p95']}ms")

    rng = result["score_range"]
    print("\ntop-1 cosine score range (the evidence for retrieval.min_score=None):")
    for label in ("answerable", "unanswerable"):
        entry = rng[label]
        if entry["n"]:
            print(f"  {label:<13} {entry['n']:2d} questions  {entry['min']:.3f} - {entry['max']:.3f}")

    if args.compare and "ablation" in result:
        ablation = result["ablation"]
        # Rendered from whatever configurations were actually run rather than from a hardcoded
        # pair, so adding a strategy to compare_configurations shows up here without a second
        # edit — and a strategy that was skipped is visibly absent instead of silently missing.
        configs = list(ablation)
        baseline = configs[0]

        print(f"\nAblation ({', '.join(configs)}), same gold set and index:\n")
        print("| Metric | " + " | ".join(configs) + f" | delta vs {baseline} |")
        print("|---" * (len(configs) + 2) + "|")

        for key in ("recall@5", "mrr@10", "ndcg@10", "precision@5"):
            values = [ablation[c][key]["mean"] for c in configs]
            best = max(values)
            cells = " | ".join(f"{v:.3f}" for v in values)
            print(f"| {key} | {cells} | {best - values[0]:+.3f} |")

    print(
        "\nNote: retrieval metrics are the whole harness. Answer-quality eval is "
        "not implemented (see README, 'What I'd do next' item 6), so an "
        "ANTHROPIC_API_KEY would change nothing above."
    )
    if result.get("_written_to"):
        print(f"\nWrote {result['_written_to']}")
    return 0


def cmd_serve(args: argparse.Namespace, cfg: Config) -> int:
    import uvicorn

    uvicorn.run(
        "insight_rag.api.app:app", host=args.host, port=args.port, log_level="info"
    )
    return 0


# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="insight-rag", description="RAG over SEC 10-K filings")
    p.add_argument("--config", help="path to a YAML config")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--debug", action="store_true", help="show tracebacks on error")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="environment and index health check").set_defaults(
        func=cmd_doctor
    )

    ing = sub.add_parser("ingest", help="build the index from downloaded filings")
    ing.add_argument("--rebuild", action="store_true", help="ignore any existing index")
    ing.set_defaults(func=cmd_ingest)

    st = sub.add_parser("stats", help="index manifest summary")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_stats)

    se = sub.add_parser("search", help="retrieval only (no API key required)")
    se.add_argument("question")
    se.add_argument("-k", type=int, default=None)
    se.add_argument("--json", action="store_true")
    se.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="full RAG answer (requires ANTHROPIC_API_KEY)")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=None)
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="run the eval harness (no API key required)")
    ev.add_argument("--compare", action="store_true", help="also run the dense/MMR ablation")
    ev.add_argument("--json", action="store_true")
    ev.add_argument("--no-write", action="store_true")
    ev.set_defaults(func=cmd_eval)

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose, args.quiet)

    try:
        cfg = load_config(args.config)
        return int(args.func(args, cfg))
    except InsightRagError as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        print(f"hint:  {exc.remediation}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if args.debug:
            raise
        print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        print("hint:  re-run with --debug for a traceback", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
