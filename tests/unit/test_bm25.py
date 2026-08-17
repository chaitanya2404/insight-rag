"""Tests for BM25 lexical retrieval and reciprocal rank fusion.

The properties asserted here are the reasons hybrid retrieval was added at all. If BM25 stops
beating the embedding on exact-term queries, or fusion stops recovering a lexical-only hit, the
whole addition is dead weight and these tests are how that becomes visible.
"""

from __future__ import annotations

import pytest

from insight_rag.retrieval.bm25 import (
    BM25Index,
    reciprocal_rank_fusion,
    tokenize,
)

CORPUS = {
    "doc-risk": (
        "Item 1A. Risk Factors. Our business is subject to supply chain disruption "
        "and foreign currency exchange rate volatility."
    ),
    "doc-goodwill": (
        "We recorded a goodwill impairment charge of $2.1 billion during fiscal 2022 "
        "related to the reporting unit."
    ),
    "doc-revenue": (
        "Total net revenue increased 8% year over year, driven by services growth "
        "and higher average selling prices."
    ),
    "doc-generic": (
        "The company operates globally and reports results in United States dollars "
        "across its operating segments."
    ),
}


def build() -> BM25Index:
    return BM25Index.build(list(CORPUS), list(CORPUS.values()))


class TestTokenize:
    def test_lowercases_and_splits_on_punctuation(self):
        assert tokenize("Risk Factors, supply-chain!") == ["risk", "factors", "supply", "chain"]

    def test_keeps_internal_dots(self):
        # "1a" and decimal figures are single tokens in a filing; splitting them turns a precise
        # query into a vague one.
        assert "10.5" in tokenize("revenue grew 10.5 percent")

    def test_drops_single_character_noise(self):
        assert tokenize("a b of the") == ["of", "the"]

    def test_does_not_stem(self):
        # "operating" and "operations" mean different things in a financial statement.
        assert tokenize("operating operations") == ["operating", "operations"]


class TestBM25Search:
    def test_finds_the_document_containing_the_exact_term(self):
        index = build()

        top = index.search("goodwill impairment", k=1)

        assert top[0][0] == "doc-goodwill"

    def test_ranks_by_score_descending(self):
        index = build()

        results = index.search("revenue growth services", k=4)

        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_returns_nothing_for_terms_absent_from_the_corpus(self):
        index = build()

        assert index.search("cryptocurrency mining", k=5) == []

    def test_empty_query_returns_nothing(self):
        assert build().search("", k=5) == []

    def test_empty_index_is_safe(self):
        assert BM25Index.build([], []).search("anything", k=5) == []

    def test_common_terms_never_score_negatively(self):
        # A term in most documents must not *penalise* a passage for containing a word the user
        # typed. Without the +1 smoothing inside the log, IDF goes negative and it would.
        index = build()

        for _, score in index.search("the company operates", k=4):
            assert score > 0

    def test_rejects_mismatched_inputs(self):
        with pytest.raises(ValueError):
            BM25Index.build(["a", "b"], ["only one text"])


class TestReciprocalRankFusion:
    def test_agreement_between_rankers_wins(self):
        dense = ["a", "b", "c"]
        lexical = ["b", "a", "d"]

        fused = reciprocal_rank_fusion([dense, lexical], k=4)

        # 'b' is 2nd and 1st; 'a' is 1st and 2nd — symmetric, so the tie breaks on id order.
        # Both must outrank 'c' and 'd', which each appear in only one list.
        top_two = {doc_id for doc_id, _ in fused[:2]}
        assert top_two == {"a", "b"}

    def test_recovers_a_document_only_one_retriever_found(self):
        dense = ["a", "b"]
        lexical = ["z"]

        fused = [doc_id for doc_id, _ in reciprocal_rank_fusion([dense, lexical], k=5)]

        # This is the entire point of hybrid retrieval: the lexical-only hit survives. An
        # intersection would discard it.
        assert "z" in fused

    def test_an_empty_ranking_contributes_nothing_and_breaks_nothing(self):
        fused = [doc_id for doc_id, _ in reciprocal_rank_fusion([["a", "b"], []], k=3)]

        assert fused == ["a", "b"]

    def test_respects_k(self):
        fused = reciprocal_rank_fusion([["a", "b", "c", "d"]], k=2)

        assert len(fused) == 2

    def test_scores_are_rank_based_not_score_based(self):
        # RRF depends only on position, which is why it can fuse cosine similarity with BM25
        # despite the two living on entirely different scales.
        fused = dict(reciprocal_rank_fusion([["a"]], k=1))

        assert fused["a"] == 1.0 / (60 + 1)
