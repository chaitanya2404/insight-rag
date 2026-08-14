"""Every dataclass that crosses a layer boundary.

This module imports nothing from the rest of the package and nothing from
anthropic / sentence_transformers. numpy only, for vectors.

Data flow:  Document -> Chunk -> EmbeddedChunk -> RetrievedChunk -> Answer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Document:
    """One SEC filing, after HTML extraction."""

    doc_id: str  # e.g. "AAPL-2024"
    ticker: str
    company: str
    cik: str
    fiscal_year: int
    form: str  # "10-K"
    filing_date: str  # ISO-8601
    accession: str
    source_url: str
    text: str
    content_hash: str  # sha256 of text

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError(f"Document {self.doc_id} has empty text")


@dataclass(frozen=True, slots=True)
class Section:
    """A structural `Item N` section of a 10-K, before token windowing."""

    item: str  # "1A", "7", "8" ...
    title: str  # "Risk Factors"
    text: str
    start_char: int
    end_char: int


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit. Never spans two Items.

    `title` / `source_url` / `company` are denormalised so retrieval and
    prompting never need a Document lookup.
    """

    chunk_id: str  # f"{doc_id}::{ordinal:04d}"
    doc_id: str
    ordinal: int
    text: str
    item: str
    item_title: str
    start_char: int
    end_char: int
    token_count: int
    company: str
    ticker: str
    fiscal_year: int
    source_url: str

    @property
    def locator(self) -> str:
        """Human-readable citation locator, e.g. 'AAPL FY2024, Item 1A'."""
        return f"{self.ticker} FY{self.fiscal_year}, Item {self.item}"

    def embedding_text(self) -> str:
        """Text actually handed to the encoder.

        The `[Item 1A Risk Factors]` breadcrumb is prepended so the section
        label participates in the similarity score - 10-K sections are
        semantically disjoint and the label is the single most useful signal.
        """
        return f"[{self.company} FY{self.fiscal_year} Item {self.item} {self.item_title}] {self.text}"


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    chunk: Chunk
    vector: np.ndarray  # float32, shape (dim,), L2-normalised


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int  # 0-based, post-rerank
    retriever: Literal["dense", "mmr"] = "dense"
    debug: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Citation:
    """A (claim, supporting span) pair, server-enriched from chunk_id."""

    chunk_id: str
    claim: str
    quote: str
    source: str | None = None
    locator: str | None = None
    verified: bool | None = None
    match_score: float | None = None


@dataclass(frozen=True, slots=True)
class Groundedness:
    """Output of the three-layer hallucination guard. See generation/verify.py."""

    status: Literal["ok", "warn", "fail"]
    quote_match_rate: float
    uncited_sentence_ratio: float
    unknown_chunk_ids: tuple[str, ...] = ()
    unsupported_quotes: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def cost_usd(self, input_per_mtok: float = 5.0, output_per_mtok: float = 25.0) -> float:
        """Estimated cost at the documented claude-opus-5 rates."""
        return (
            self.input_tokens * input_per_mtok / 1_000_000
            + self.output_tokens * output_per_mtok / 1_000_000
        )


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    sufficient_context: bool
    citations: tuple[Citation, ...]
    contexts: tuple[RetrievedChunk, ...]
    model: str
    usage: TokenUsage
    latency_ms: int
    groundedness: Groundedness | None = None


# --------------------------------------------------------------------------- #
# Index metadata
# --------------------------------------------------------------------------- #


SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class IndexManifest:
    """Everything that must match for an index to be reusable.

    A mismatch in any field except corpus_fingerprint / num_* is a hard error:
    querying a MiniLM index with BGE vectors is a silent wrong-answer bug, and
    this turns it into a loud startup failure.
    """

    schema_version: int
    embedding_model: str
    embedding_dim: int
    normalize: bool
    chunker: str
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    corpus_fingerprint: str
    num_docs: int
    num_chunks: int
    created_at: str
    build_seconds: float
    # Also chunk-id-affecting: dropping a section renumbers every later chunk
    # in that document, which silently invalidates gold-set labels.
    min_section_tokens: int = 50
    drop_items: tuple[str, ...] = ("15",)

    # Fields that force a full rebuild when they change. `load_index` compares
    # exactly this list via `incompatible_with`, so the declared invariant and
    # the enforced one cannot drift apart.
    REBUILD_KEYS = (
        "schema_version",
        "embedding_model",
        "embedding_dim",
        "normalize",
        "chunker",
        "chunk_size_tokens",
        "chunk_overlap_tokens",
        "min_section_tokens",
        "drop_items",
    )

    def __post_init__(self) -> None:
        # JSON round-trips tuples as lists; normalise so comparisons hold.
        object.__setattr__(self, "drop_items", tuple(self.drop_items))

    def incompatible_with(self, other: IndexManifest) -> list[str]:
        """Return the names of REBUILD_KEYS fields that differ."""
        return [k for k in self.REBUILD_KEYS if getattr(self, k) != getattr(other, k)]
