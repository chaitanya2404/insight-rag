"""Shared fixtures. Everything here is inline strings - no network, no model."""

from __future__ import annotations

import pytest

from insight_rag.embedding.fake import FakeEmbedder
from insight_rag.indexing.numpy_store import NumpyVectorStore
from insight_rag.types import Chunk, Document, EmbeddedChunk, Section


@pytest.fixture
def doc() -> Document:
    return Document(
        doc_id="TEST-2024",
        ticker="TEST",
        company="Test Corp",
        cik="0000000001",
        fiscal_year=2024,
        form="10-K",
        filing_date="2024-11-01",
        accession="0000000001-24-000001",
        source_url="https://example.com/test-2024.htm",
        text="Item 1. Business\nWe make widgets.\nItem 1A. Risk Factors\nWidgets may fail.",
        content_hash="abc123",
    )


@pytest.fixture
def section() -> Section:
    words = " ".join(f"word{i}" for i in range(120))
    return Section(
        item="1A",
        title="Risk Factors",
        text=f"Item 1A. Risk Factors {words}",
        start_char=100,
        end_char=100 + len(words),
    )


def make_chunk(
    chunk_id: str = "TEST-2024::0000",
    text: str = "The company reported net sales of $394,328 million for fiscal 2022.",
    item: str = "7",
    ordinal: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="TEST-2024",
        ordinal=ordinal,
        text=text,
        item=item,
        item_title="Management's Discussion and Analysis",
        start_char=0,
        end_char=len(text),
        token_count=len(text.split()),
        company="Test Corp",
        ticker="TEST",
        fiscal_year=2024,
        source_url="https://example.com/test-2024.htm",
    )


@pytest.fixture
def chunk_factory():
    return make_chunk


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dim=32)


@pytest.fixture
def store(embedder: FakeEmbedder) -> NumpyVectorStore:
    texts = [
        "Apple reported net sales of $394,328 million for fiscal 2022.",
        "Microsoft cloud revenue grew during the fiscal year.",
        "Walmart comparable sales exclude stores that changed size by more than five percent.",
        "Johnson & Johnson had approximately 131,900 employees worldwide.",
        "Procter & Gamble targets core EPS growth of mid-to-high single digits.",
    ]
    chunks = [
        make_chunk(chunk_id=f"TEST-2024::{i:04d}", text=t, ordinal=i)
        for i, t in enumerate(texts)
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    return NumpyVectorStore.from_embedded(
        [EmbeddedChunk(chunk=c, vector=v) for c, v in zip(chunks, vectors, strict=True)]
    )
