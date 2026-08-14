"""Chunking invariants.

These are the behaviours that break silently in RAG systems: an off-by-one in
overlap, a window that overshoots the encoder limit, a section boundary landing
in the table of contents.
"""

from __future__ import annotations

import pytest

from insight_rag.chunking.sec_chunker import _window_words, chunk_document, chunk_section
from insight_rag.ingestion.extract import (
    find_item_offsets,
    html_to_text,
    split_sections,
)
from insight_rag.types import Document, Section


class DenseTokenizer:
    """Emits 2 tokens per whitespace word.

    Stands in for the real wordpiece tokenizer on token-dense 10-K text
    (financial tables, `$1,234,567`, `(12.3)%`), where the true ratio is well
    above the 1.3 the word budget assumes and every window has to shrink.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(2 * len(text.split())))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        raise NotImplementedError


class TestWindowing:
    def test_overlap_is_exact(self):
        words = list(range(100))
        spans = _window_words(words, size=10, overlap=3)
        # stride = size - overlap = 7
        assert spans[0] == (0, 10)
        assert spans[1] == (7, 17)
        assert spans[2] == (14, 24)

    def test_covers_every_word(self):
        words = list(range(95))
        spans = _window_words(words, size=10, overlap=2)
        covered: set[int] = set()
        for start, end in spans:
            covered.update(range(start, end))
        assert covered == set(range(95))

    def test_short_input_yields_one_window(self):
        assert _window_words(list(range(5)), size=10, overlap=2) == [(0, 5)]

    def test_empty_yields_nothing(self):
        assert _window_words([], size=10, overlap=2) == []

    def test_overlap_must_be_smaller_than_size(self):
        with pytest.raises(ValueError, match="overlap_tokens"):
            _window_words(list(range(20)), size=5, overlap=5)

    def test_terminates_with_large_overlap(self):
        # A stride of 1 must still terminate rather than loop forever.
        spans = _window_words(list(range(30)), size=10, overlap=9)
        assert spans[-1][1] == 30
        assert len(spans) == 21


class TestChunkSection:
    def test_never_exceeds_token_budget(self, section, doc):
        chunks = chunk_section(section, doc, None, size_tokens=20, overlap_tokens=4, ordinal_start=0)
        assert chunks
        assert all(c.token_count <= 20 for c in chunks)

    def test_chunks_inherit_section_item(self, section, doc):
        chunks = chunk_section(section, doc, None, 30, 5, 0)
        assert all(c.item == "1A" for c in chunks)
        assert all(c.item_title == "Risk Factors" for c in chunks)

    def test_ordinals_are_sequential_and_ids_unique(self, section, doc):
        chunks = chunk_section(section, doc, None, 30, 5, ordinal_start=7)
        assert [c.ordinal for c in chunks] == list(range(7, 7 + len(chunks)))
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    def test_empty_section_yields_nothing(self, doc):
        empty = Section(item="4", title="Mine Safety", text="   ", start_char=0, end_char=3)
        assert chunk_section(empty, doc, None, 30, 5, 0) == []

    def test_no_words_are_dropped_when_windows_shrink(self, doc):
        # The window is sized from a 1.3 tokens/word assumption; this tokenizer
        # returns 2.0, so every window must shrink. The next window has to
        # resume from the shrunk end, or the words in between reach no chunk.
        words = [f"word{i}" for i in range(600)]
        section = Section(
            item="7",
            title="Management's Discussion",
            text=" ".join(words),
            start_char=0,
            end_char=len(" ".join(words)),
        )
        chunks = chunk_section(
            section, doc, DenseTokenizer(), size_tokens=256, overlap_tokens=51, ordinal_start=0
        )
        assert chunks
        assert all(c.token_count <= 256 for c in chunks)

        emitted: set[str] = set()
        for c in chunks:
            emitted.update(c.text.split())
        assert emitted == set(words), f"{len(set(words) - emitted)} words reached no chunk"

    def test_offsets_locate_the_chunk_in_the_section(self, doc):
        words = [f"w{i}" for i in range(400)]
        text = " ".join(words)
        section = Section(item="1A", title="Risk Factors", text=text, start_char=0, end_char=len(text))
        for c in chunk_section(section, doc, DenseTokenizer(), 256, 51, 0):
            assert text[c.start_char : c.end_char] == c.text


class TestSectionSplitting:
    # A real 10-K opens with a table of contents listing every Item, so a naive
    # regex finds each label twice. The body occurrence is always the later one.
    TOC_DOC = """\
FORM 10-K TABLE OF CONTENTS
Item 1. Business 3
Item 1A. Risk Factors 8
Item 7. Management's Discussion 30

PART I
Item 1. Business
We design and sell widgets across many markets and regions worldwide.
Item 1A. Risk Factors
Our operations depend on a small number of suppliers for critical parts.
Item 7. Management's Discussion
Net sales increased due to higher widget volume during the period.
"""

    def test_takes_last_occurrence_not_toc(self):
        offsets = find_item_offsets(self.TOC_DOC)
        body_start = self.TOC_DOC.index("PART I")
        for item, off in offsets.items():
            assert off > body_start, f"Item {item} resolved into the table of contents"

    def test_recovers_each_section_once(self):
        sections = split_sections(self.TOC_DOC)
        assert [s.item for s in sections] == ["1", "1A", "7"]

    def test_sections_carry_correct_body_text(self):
        sections = {s.item: s.text for s in split_sections(self.TOC_DOC)}
        assert "suppliers for critical parts" in sections["1A"]
        assert "suppliers for critical parts" not in sections["1"]
        assert "higher widget volume" in sections["7"]

    def test_sections_do_not_overlap(self):
        sections = split_sections(self.TOC_DOC)
        for a, b in zip(sections, sections[1:], strict=False):
            assert a.end_char <= b.start_char

    def test_document_with_no_items(self):
        assert split_sections("Just some prose with no item headings at all.") == []


class TestHtmlExtraction:
    def test_strips_tags_and_scripts(self):
        html = (
            "<html><body><script>var x=1;</script><style>p{}</style>"
            "<p>Item 1. Business</p><p>We sell widgets.</p></body></html>"
        )
        text = html_to_text(html)
        assert "var x" not in text
        assert "Item 1. Business" in text
        assert "We sell widgets." in text

    def test_normalises_nonbreaking_space(self):
        assert "\xa0" not in html_to_text("<p>Item\xa01.\xa0Business</p>")


class TestChunkDocument:
    def test_drops_boilerplate_items(self, doc):
        long_text = " ".join(f"word{i}" for i in range(200))
        sections = [
            Section(item="1A", title="Risk Factors", text=long_text, start_char=0, end_char=100),
            Section(item="15", title="Exhibits", text=long_text, start_char=100, end_char=200),
        ]
        chunks = chunk_document(doc, sections, None, 50, 10, min_section_tokens=5, drop_items=("15",))
        assert {c.item for c in chunks} == {"1A"}

    def test_drops_stub_sections(self, doc):
        sections = [
            Section(item="4", title="Mine Safety", text="None.", start_char=0, end_char=5),
            Section(
                item="1A",
                title="Risk Factors",
                text=" ".join(f"w{i}" for i in range(200)),
                start_char=5,
                end_char=100,
            ),
        ]
        chunks = chunk_document(doc, sections, None, 50, 10, min_section_tokens=50)
        assert {c.item for c in chunks} == {"1A"}

    def test_chunks_never_span_two_items(self, doc):
        a = " ".join(f"alpha{i}" for i in range(80))
        b = " ".join(f"beta{i}" for i in range(80))
        sections = [
            Section(item="1", title="Business", text=a, start_char=0, end_char=len(a)),
            Section(
                item="1A",
                title="Risk Factors",
                text=b,
                start_char=len(a),
                end_char=len(a) + len(b),
            ),
        ]
        chunks = chunk_document(doc, sections, None, 200, 20, min_section_tokens=5)
        for c in chunks:
            has_alpha = "alpha" in c.text
            has_beta = "beta" in c.text
            assert not (has_alpha and has_beta), "chunk crossed a section boundary"

    def test_chunk_offsets_slice_back_out_of_the_document(self):
        # The chunker's contract: a citation can be sliced straight out of
        # Document.text. Chunk text is whitespace-collapsed, so the slice is
        # compared after the same collapsing.
        alpha = "\n".join(
            " ".join(f"alpha{10 * line + i}" for i in range(10)) for line in range(30)
        )
        beta = "\n".join(
            " ".join(f"beta{10 * line + i}" for i in range(10)) for line in range(30)
        )
        text = (
            "FORM 10-K TABLE OF CONTENTS\n"
            "Item 1. Business 3\n"
            "Item 1A. Risk Factors 8\n\n"
            "PART I\n"
            f"Item 1. Business\n{alpha}\n"
            f"Item 1A. Risk Factors\n{beta}\n"
        )
        document = Document(
            doc_id="OFF-2024",
            ticker="OFF",
            company="Offset Corp",
            cik="0000000002",
            fiscal_year=2024,
            form="10-K",
            filing_date="2024-11-01",
            accession="0000000002-24-000001",
            source_url="https://example.com/off-2024.htm",
            text=text,
            content_hash="hash",
        )
        chunks = chunk_document(
            document, split_sections(text), None, 50, 10, min_section_tokens=5
        )
        assert len(chunks) > 4
        for c in chunks:
            sliced = " ".join(text[c.start_char : c.end_char].split())
            assert sliced == c.text, f"{c.chunk_id} offsets do not locate its text"

    def test_embedding_text_carries_breadcrumb(self, chunk_factory):
        chunk = chunk_factory(item="1A")
        assert chunk.embedding_text().startswith("[Test Corp FY2024 Item 1A")
        assert chunk.text in chunk.embedding_text()
