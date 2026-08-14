"""Two-stage chunking: structural Item split, then fixed token windows.

Why not one generic recursive splitter:

1. 10-K sections are semantically disjoint. Risk-factor language and
   revenue-recognition language must never share a chunk, so windows never
   cross an Item boundary.
2. The Item label is the most useful retrieval filter *and* the natural
   citation unit, so it rides along on every chunk.

Why 256 tokens: it is the verified `max_seq_length` of all-MiniLM-L6-v2. This
is the single most common silent bug in RAG projects - chunk at 512, the
encoder truncates at 256, and half of every chunk is unretrievable with no
error anywhere.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import Protocol

from ..types import Chunk, Document, Section

log = logging.getLogger(__name__)


class Tokenizer(Protocol):
    """Minimal tokenizer surface. HuggingFace tokenizers satisfy this."""

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = ...) -> str: ...


class WhitespaceTokenizer:
    """Deterministic offline fallback, used in unit tests.

    Approximates a wordpiece tokenizer closely enough for chunk-boundary tests
    without pulling in torch. Not used in production paths.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raise NotImplementedError("WhitespaceTokenizer decodes via window_words instead")


def _window_words(
    words: list[str],
    size: int,
    overlap: int,
    fit: Callable[[int, int], int] | None = None,
) -> list[tuple[int, int]]:
    """Return (start, end) word-index spans with the requested overlap.

    `fit(start, end) -> accepted_end` lets the caller shrink a window to satisfy
    a constraint a word count cannot see (the model's real tokenizer). The
    *accepted* end drives the next window's start, so words a window gives up
    are always picked up by the following one. Precomputing a fixed stride from
    the requested size instead is the classic silent data-loss bug in token
    windowing: on token-dense text (financial tables, `$1,234,567`, `(12.3)%`)
    every window shrinks, the stride does not, and the words in between land in
    no chunk at all.
    """
    if size <= 0:
        raise ValueError("size_tokens must be positive")
    if overlap >= size:
        raise ValueError(f"overlap_tokens ({overlap}) must be < size_tokens ({size})")
    if not words:
        return []

    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        if fit is not None:
            end = min(end, max(start + 1, fit(start, end)))
        spans.append((start, end))
        if end >= len(words):
            break
        # Resume from the accepted end, not from a fixed stride.
        start = max(start + 1, end - overlap)
    return spans


def chunk_section(
    section: Section,
    doc: Document,
    tokenizer: Tokenizer | None,
    size_tokens: int,
    overlap_tokens: int,
    ordinal_start: int,
) -> list[Chunk]:
    """Window one section into <= size_tokens chunks.

    Windowing is done on whitespace words and then *verified* against the real
    tokenizer: a wordpiece tokenizer emits more tokens than words, so a
    word-count window can overshoot. When it does, the window is shrunk until
    it fits, and the *next* window resumes from the shrunk end so no words are
    dropped. This keeps the hard guarantee (every chunk <= size_tokens under
    the model's own tokenizer) without a slow token-by-token decode loop.
    """
    # Word text and its offset inside the section, in one pass. The offsets are
    # what makes a chunk citable: they are exact positions, not a `find()` of
    # the first word (which resolves to the first occurrence anywhere in the
    # section and is wrong for every chunk after the first).
    matches = list(re.finditer(r"\S+", section.text))
    if not matches:
        return []
    words = [m.group() for m in matches]
    starts = [m.start() for m in matches]
    ends = [m.end() for m in matches]

    # Start conservatively: assume ~1.3 tokens per whitespace word, the ratio
    # observed on 10-K prose with the MiniLM wordpiece vocabulary.
    word_budget = max(1, int(size_tokens / 1.3))
    word_overlap = max(0, int(overlap_tokens / 1.3))

    chunks: list[Chunk] = []
    ordinal = ordinal_start
    token_counts: dict[int, int] = {}

    def fit(w_start: int, w_end: int) -> int:
        """Shrink a window from its end until the real tokenizer accepts it."""
        piece = words[w_start:w_end]
        n_tokens = _count(tokenizer, " ".join(piece))
        while n_tokens > size_tokens and len(piece) > 1:
            drop = max(1, int(len(piece) * (1 - size_tokens / n_tokens)) + 1)
            piece = piece[: len(piece) - drop]
            n_tokens = _count(tokenizer, " ".join(piece))
        token_counts[w_start] = n_tokens
        return w_start + len(piece)

    for w_start, w_end in _window_words(words, word_budget, word_overlap, fit=fit):
        piece_words = words[w_start:w_end]
        text = " ".join(piece_words)
        if not text.strip():
            continue
        n_tokens = token_counts[w_start]

        # Character offsets are relative to the whole document, so the source
        # span of a citation can be sliced straight out of Document.text
        # (identical to `text` after whitespace collapsing).
        start_char = section.start_char + starts[w_start]
        end_char = section.start_char + ends[w_end - 1]

        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{ordinal:04d}",
                doc_id=doc.doc_id,
                ordinal=ordinal,
                text=text,
                item=section.item,
                item_title=section.title,
                start_char=start_char,
                end_char=end_char,
                token_count=n_tokens,
                company=doc.company,
                ticker=doc.ticker,
                fiscal_year=doc.fiscal_year,
                source_url=doc.source_url,
            )
        )
        ordinal += 1

    return chunks


def _count(tokenizer: Tokenizer | None, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_document(
    doc: Document,
    sections: list[Section],
    tokenizer: Tokenizer | None = None,
    size_tokens: int = 256,
    overlap_tokens: int = 51,
    min_section_tokens: int = 50,
    drop_items: tuple[str, ...] = ("15",),
) -> list[Chunk]:
    """Chunk a whole filing.

    Sections shorter than `min_section_tokens` are dropped: 10-K section sizes
    are extremely skewed (Item 1A can be 12k tokens while Item 4 is 24), and
    single-sentence stub sections add nothing but index noise.

    `drop_items` removes Item 15, the exhibit index - near-identical boilerplate
    across every filing, which otherwise produces high-similarity near-duplicate
    chunks that crowd out real answers.
    """
    chunks: list[Chunk] = []
    ordinal = 0
    skipped_small = 0

    for section in sections:
        if section.item in drop_items:
            continue
        if _count(tokenizer, section.text) < min_section_tokens:
            skipped_small += 1
            continue
        produced = chunk_section(
            section, doc, tokenizer, size_tokens, overlap_tokens, ordinal
        )
        chunks.extend(produced)
        ordinal += len(produced)

    log.info(
        "chunk.complete doc_id=%s sections=%d skipped_small=%d chunks=%d",
        doc.doc_id,
        len(sections),
        skipped_small,
        len(chunks),
    )
    return chunks
