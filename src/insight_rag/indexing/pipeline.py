"""Build the index: raw HTML on disk -> Documents -> Chunks -> vectors -> index dir.

This is the only module that knows the whole pipeline order. Each stage below
it knows only its own job.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from ..chunking.sec_chunker import chunk_document
from ..config import Config
from ..embedding.base import Embedder
from ..embedding.fake import FakeEmbedder
from ..errors import CorpusEmptyError
from ..indexing.numpy_store import NumpyVectorStore
from ..ingestion.extract import content_hash, html_to_text, split_sections
from ..types import SCHEMA_VERSION, Chunk, Document, EmbeddedChunk, IndexManifest

log = logging.getLogger(__name__)

# Identifies the chunking implementation in the manifest. Bump it when a change
# to sec_chunker.py alters chunk boundaries, so stale indexes fail loudly.
CHUNKER_ID = "sec-structural-v2"


def load_documents(raw_dir: Path) -> list[Document]:
    """Read every downloaded filing and extract its text."""
    if not raw_dir.exists():
        raise CorpusEmptyError(f"{raw_dir} does not exist")

    metas = sorted(raw_dir.glob("*.json"))
    metas = [m for m in metas if m.name != "corpus_manifest.json"]
    if not metas:
        raise CorpusEmptyError(f"no filings in {raw_dir}")

    docs: list[Document] = []
    for meta_path in metas:
        meta = json.loads(meta_path.read_text())
        html_path = raw_dir / f"{meta['doc_id']}.html"
        if not html_path.exists():
            log.warning("ingest.missing_html doc_id=%s", meta["doc_id"])
            continue

        started = time.perf_counter()
        text = html_to_text(html_path.read_text(encoding="utf-8"))
        if not text.strip():
            log.warning("ingest.empty_text doc_id=%s", meta["doc_id"])
            continue

        docs.append(
            Document(
                doc_id=meta["doc_id"],
                ticker=meta["ticker"],
                company=meta["company"],
                cik=meta["cik"],
                fiscal_year=int(meta["fiscal_year"]),
                form=meta["form"],
                filing_date=meta["filing_date"],
                accession=meta["accession"],
                source_url=meta["source_url"],
                text=text,
                content_hash=content_hash(text),
            )
        )
        log.info(
            "ingest.document doc_id=%s chars=%d words=%d ms=%.0f",
            meta["doc_id"],
            len(text),
            len(text.split()),
            (time.perf_counter() - started) * 1000,
        )

    if not docs:
        raise CorpusEmptyError(f"no readable filings in {raw_dir}")
    return docs


def build_chunks(docs: list[Document], cfg: Config, tokenizer=None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        sections = split_sections(doc.text)
        produced = chunk_document(
            doc,
            sections,
            tokenizer=tokenizer,
            size_tokens=cfg.chunking.size_tokens,
            overlap_tokens=cfg.chunking.overlap_tokens,
            min_section_tokens=cfg.chunking.min_section_tokens,
            drop_items=tuple(cfg.chunking.drop_items),
        )
        chunks.extend(produced)
    return chunks


def corpus_fingerprint(docs: list[Document]) -> str:
    """Order-independent fingerprint of the corpus content."""
    parts = sorted(f"{d.doc_id}:{d.content_hash}" for d in docs)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def make_embedder(cfg: Config) -> Embedder:
    if cfg.embedding.provider == "fake":
        return FakeEmbedder()
    from ..embedding.sentence_transformer import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(
        model_id=cfg.embedding.model_id,
        device=cfg.embedding.device,
        batch_size=cfg.embedding.batch_size,
        normalize=cfg.embedding.normalize,
    )


def build_index(cfg: Config, show_progress: bool = True) -> tuple[NumpyVectorStore, IndexManifest]:
    """Full rebuild. Returns the store and its manifest, and writes both to disk."""
    started = time.perf_counter()

    docs = load_documents(cfg.raw_dir)
    embedder = make_embedder(cfg)

    # Chunk against the model's own tokenizer so the <= size_tokens guarantee
    # holds under the exact vocabulary that will encode the text.
    tokenizer = getattr(embedder, "tokenizer", None)
    if tokenizer is not None:
        # We call encode() on whole sections purely to COUNT tokens before
        # windowing them down. transformers logs a scary "sequence length is
        # longer than the specified maximum" warning for that, which is
        # meaningless here - nothing is fed to the model at this length.
        # Raising model_max_length on the counting tokenizer silences it
        # without affecting encoding, which goes through SentenceTransformer.
        try:
            tokenizer.model_max_length = int(1e9)
        except Exception:  # pragma: no cover - tokenizer variant without it
            pass
    chunks = build_chunks(docs, cfg, tokenizer=tokenizer)
    if not chunks:
        raise CorpusEmptyError("chunking produced no chunks")

    max_tokens = max(c.token_count for c in chunks)
    log.info(
        "chunk.total docs=%d chunks=%d max_tokens=%d mean_tokens=%.0f",
        len(docs),
        len(chunks),
        max_tokens,
        sum(c.token_count for c in chunks) / len(chunks),
    )

    embed_started = time.perf_counter()
    texts = [c.embedding_text() for c in chunks]
    if isinstance(embedder, FakeEmbedder):
        vectors = embedder.embed_documents(texts)
    else:
        vectors = embedder.embed_documents(texts, show_progress=show_progress)  # type: ignore[call-arg]
    log.info(
        "embed.complete n=%d dim=%d seconds=%.1f",
        len(texts),
        embedder.dim,
        time.perf_counter() - embed_started,
    )

    store = NumpyVectorStore.from_embedded(
        [EmbeddedChunk(chunk=c, vector=v) for c, v in zip(chunks, vectors, strict=True)]
    )

    build_seconds = time.perf_counter() - started
    manifest = IndexManifest(
        schema_version=SCHEMA_VERSION,
        embedding_model=embedder.model_id,
        embedding_dim=embedder.dim,
        normalize=cfg.embedding.normalize,
        chunker=CHUNKER_ID,
        chunk_size_tokens=cfg.chunking.size_tokens,
        chunk_overlap_tokens=cfg.chunking.overlap_tokens,
        min_section_tokens=cfg.chunking.min_section_tokens,
        drop_items=tuple(cfg.chunking.drop_items),
        corpus_fingerprint=corpus_fingerprint(docs),
        num_docs=len(docs),
        num_chunks=len(chunks),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        build_seconds=round(build_seconds, 2),
    )

    store.save(cfg.index_dir, manifest)
    log.info("index.complete chunks=%d seconds=%.1f", len(chunks), build_seconds)
    return store, manifest


def load_index(cfg: Config) -> tuple[NumpyVectorStore, IndexManifest]:
    """Load a persisted index and verify it matches the current config.

    A mismatch between the index's embedding model and the configured one is
    the classic silent wrong-answer bug (querying a MiniLM index with BGE
    vectors). Turn it into a loud startup error instead.

    Every field in `IndexManifest.REBUILD_KEYS` is compared, so a knob that
    changes chunk boundaries (overlap, min_section_tokens, drop_items) or the
    vector geometry (normalize) can never silently reuse the old index.
    `embedding_dim` is carried over from the loaded manifest because it is a
    function of `embedding_model`, which is compared, and a genuine dim
    mismatch is caught loudly at query time by `NumpyVectorStore.search`.
    """
    from dataclasses import replace

    from ..errors import IndexStaleError

    store, manifest = NumpyVectorStore.load(cfg.index_dir)

    expected_model = (
        FakeEmbedder().model_id if cfg.embedding.provider == "fake" else cfg.embedding.model_id
    )
    expected = replace(
        manifest,
        schema_version=SCHEMA_VERSION,
        embedding_model=expected_model,
        normalize=cfg.embedding.normalize,
        chunker=CHUNKER_ID,
        chunk_size_tokens=cfg.chunking.size_tokens,
        chunk_overlap_tokens=cfg.chunking.overlap_tokens,
        min_section_tokens=cfg.chunking.min_section_tokens,
        drop_items=tuple(cfg.chunking.drop_items),
    )

    drift = manifest.incompatible_with(expected)
    if drift:
        raise IndexStaleError(
            "index does not match the current configuration: "
            + "; ".join(f"{k} ({getattr(manifest, k)} -> {getattr(expected, k)})" for k in drift)
        )
    return store, manifest
