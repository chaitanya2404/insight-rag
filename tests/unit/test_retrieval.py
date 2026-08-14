"""Vector store, ranking, and MMR.

FakeEmbedder passing here proves ranking mechanics, NOT semantic quality.
Quality claims belong to `insight-rag eval` and the README, never to this file.
"""

from __future__ import annotations

import numpy as np
import pytest

from insight_rag.embedding.base import assert_normalized
from insight_rag.embedding.fake import FakeEmbedder
from insight_rag.errors import IndexNotFoundError, RetrievalError
from insight_rag.evaluation.metrics import (
    bootstrap_ci,
    coverage_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from insight_rag.indexing.numpy_store import NumpyVectorStore
from insight_rag.retrieval.retriever import Retriever, mmr_select
from insight_rag.types import SCHEMA_VERSION, IndexManifest


class TestFakeEmbedder:
    def test_deterministic(self):
        a, b = FakeEmbedder(16), FakeEmbedder(16)
        np.testing.assert_array_equal(a.embed_query("hello"), b.embed_query("hello"))

    def test_normalised(self):
        vecs = FakeEmbedder(16).embed_documents(["a", "b", "c"])
        assert_normalized(vecs)

    def test_different_text_different_vector(self):
        e = FakeEmbedder(16)
        assert not np.allclose(e.embed_query("alpha"), e.embed_query("beta"))

    def test_empty_input(self):
        assert FakeEmbedder(16).embed_documents([]).shape == (0, 16)


class TestSearch:
    def test_exact_match_ranks_first(self, store, embedder):
        query = "Walmart comparable sales exclude stores that changed size by more than five percent."
        results = store.search(embedder.embed_query(query), k=3)
        assert results[0][0].chunk_id == "TEST-2024::0002"

    def test_scores_sorted_descending(self, store, embedder):
        results = store.search(embedder.embed_query("net sales"), k=5)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_scores_within_cosine_range(self, store, embedder):
        for _, score in store.search(embedder.embed_query("anything"), k=5):
            assert -1.0001 <= score <= 1.0001

    def test_k_larger_than_corpus_returns_all(self, store, embedder):
        assert len(store.search(embedder.embed_query("q"), k=999)) == len(store)

    def test_empty_store_returns_empty(self, embedder):
        empty = NumpyVectorStore(np.zeros((0, 32), dtype=np.float32), [])
        assert empty.search(embedder.embed_query("q"), k=5) == []

    def test_dimension_mismatch_is_loud(self, store):
        # Querying a MiniLM index with BGE vectors is a silent wrong-answer bug;
        # it must fail rather than return garbage.
        with pytest.raises(RetrievalError, match="dim"):
            store.search(np.zeros(999, dtype=np.float32), k=3)

    def test_get_by_id(self, store):
        assert store.get("TEST-2024::0001") is not None
        assert store.get("nope") is None


class TestPersistence:
    def _manifest(self, n: int) -> IndexManifest:
        from insight_rag.indexing.pipeline import CHUNKER_ID

        return IndexManifest(
            schema_version=SCHEMA_VERSION,
            embedding_model="fake-hash-32",
            embedding_dim=32,
            normalize=True,
            chunker=CHUNKER_ID,
            chunk_size_tokens=256,
            chunk_overlap_tokens=51,
            corpus_fingerprint="deadbeef",
            num_docs=1,
            num_chunks=n,
            created_at="2026-01-01T00:00:00+00:00",
            build_seconds=1.0,
        )

    def test_round_trip_is_identical(self, store, embedder, tmp_path):
        store.save(tmp_path, self._manifest(len(store)))
        loaded, manifest = NumpyVectorStore.load(tmp_path)

        np.testing.assert_array_equal(store.vectors, loaded.vectors)
        assert [c.chunk_id for c in store.chunks] == [c.chunk_id for c in loaded.chunks]
        assert manifest.num_chunks == len(store)

        q = embedder.embed_query("net sales")
        before = [(c.chunk_id, round(s, 6)) for c, s in store.search(q, 3)]
        after = [(c.chunk_id, round(s, 6)) for c, s in loaded.search(q, 3)]
        assert before == after

    def test_missing_index_raises(self, tmp_path):
        with pytest.raises(IndexNotFoundError):
            NumpyVectorStore.load(tmp_path / "nothing")

    def test_row_count_mismatch_is_caught(self, store, tmp_path):
        store.save(tmp_path, self._manifest(len(store) + 1))  # lie about the count
        with pytest.raises(RetrievalError, match="corrupt"):
            NumpyVectorStore.load(tmp_path)


class TestIndexStalenessGuard:
    """Every REBUILD_KEYS field must be enforced, not just the three that used
    to be hand-compared. Overlap and normalize drift used to reuse the old
    index silently, so an A/B on either measured nothing."""

    def _cfg(self, tmp_path):
        from insight_rag.config import Config

        cfg = Config()
        cfg.index.dir = str(tmp_path)
        cfg.embedding.provider = "fake"
        cfg.embedding.model_id = "fake-hash-32"
        return cfg

    def _saved(self, store, tmp_path):
        from insight_rag.indexing.pipeline import CHUNKER_ID

        cfg = self._cfg(tmp_path)
        store.save(
            tmp_path,
            IndexManifest(
                schema_version=SCHEMA_VERSION,
                embedding_model="fake-hash-384",
                embedding_dim=32,
                normalize=cfg.embedding.normalize,
                chunker=CHUNKER_ID,
                chunk_size_tokens=cfg.chunking.size_tokens,
                chunk_overlap_tokens=cfg.chunking.overlap_tokens,
                min_section_tokens=cfg.chunking.min_section_tokens,
                drop_items=tuple(cfg.chunking.drop_items),
                corpus_fingerprint="deadbeef",
                num_docs=1,
                num_chunks=len(store),
                created_at="2026-01-01T00:00:00+00:00",
                build_seconds=1.0,
            ),
        )
        return cfg

    def test_matching_config_loads(self, store, tmp_path):
        from insight_rag.indexing.pipeline import load_index

        cfg = self._saved(store, tmp_path)
        loaded, manifest = load_index(cfg)
        assert len(loaded) == len(store)
        assert manifest.corpus_fingerprint == "deadbeef"

    @pytest.mark.parametrize(
        "section,key,value,expected",
        [
            ("chunking", "overlap_tokens", 13, "chunk_overlap_tokens"),
            ("chunking", "size_tokens", 128, "chunk_size_tokens"),
            ("chunking", "min_section_tokens", 5, "min_section_tokens"),
            ("chunking", "drop_items", ("15", "16"), "drop_items"),
            ("embedding", "normalize", False, "normalize"),
            ("embedding", "provider", "sentence_transformer", "embedding_model"),
        ],
    )
    def test_drift_is_loud(self, store, tmp_path, section, key, value, expected):
        from insight_rag.errors import IndexStaleError
        from insight_rag.indexing.pipeline import load_index

        cfg = self._saved(store, tmp_path)
        setattr(getattr(cfg, section), key, value)
        with pytest.raises(IndexStaleError, match=expected):
            load_index(cfg)


class TestGoldSetGuard:
    """Gold-set labels are positional chunk ids, so scoring them against a
    different index build silently produces wrong numbers rather than an
    error. The manifest check is what makes that loud."""

    def _manifest(self) -> IndexManifest:
        from insight_rag.indexing.pipeline import CHUNKER_ID

        return IndexManifest(
            schema_version=SCHEMA_VERSION,
            embedding_model="fake-hash-32",
            embedding_dim=32,
            normalize=True,
            chunker=CHUNKER_ID,
            chunk_size_tokens=256,
            chunk_overlap_tokens=51,
            corpus_fingerprint="7c80f7b18ed706d8",
            num_docs=19,
            num_chunks=5780,
            created_at="2026-01-01T00:00:00+00:00",
            build_seconds=1.0,
        )

    def _gold(self, **overrides):
        built = {
            "corpus_fingerprint": "7c80f7b18ed706d8",
            "num_chunks": 5780,
            "num_docs": 19,
            "embedding_model": "fake-hash-32",
        }
        built.update(overrides)
        return {"built_against_index": built, "questions": []}

    def test_matching_gold_set_passes(self):
        from insight_rag.evaluation.runner import check_gold_against_index

        check_gold_against_index(self._gold(), self._manifest())

    @pytest.mark.parametrize(
        "key,value",
        [
            ("corpus_fingerprint", "0000000000000000"),
            ("num_chunks", 5205),
            ("num_docs", 18),
            ("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        ],
    )
    def test_mismatch_is_loud(self, key, value):
        from insight_rag.errors import GoldSetStaleError
        from insight_rag.evaluation.runner import check_gold_against_index

        with pytest.raises(GoldSetStaleError, match=key):
            check_gold_against_index(self._gold(**{key: value}), self._manifest())

    def test_missing_provenance_block_is_loud(self):
        from insight_rag.errors import GoldSetStaleError
        from insight_rag.evaluation.runner import check_gold_against_index

        with pytest.raises(GoldSetStaleError, match="built_against_index"):
            check_gold_against_index({"questions": []}, self._manifest())


class TestMMR:
    def _fixture(self):
        # d0 and d1 are near-duplicates; d2 is different. A diversifying
        # selector should prefer d0 then d2, not d0 then d1.
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vecs = np.array(
            [[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.6, 0.0, 0.8]], dtype=np.float32
        )
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        # candidate_scores are the dense scores the store already computed.
        return vecs, vecs @ query

    def test_lambda_one_is_pure_relevance(self):
        vecs, scores = self._fixture()
        picked = [i for i, _ in mmr_select(vecs, scores, k=3, lambda_mult=1.0)]
        assert picked == list(np.argsort(-scores))

    def test_low_lambda_demotes_near_duplicate(self):
        vecs, scores = self._fixture()
        picked = [i for i, _ in mmr_select(vecs, scores, k=2, lambda_mult=0.3)]
        assert picked == [0, 2], "MMR kept the near-duplicate instead of diversifying"

    def test_respects_k(self):
        vecs, scores = self._fixture()
        assert len(mmr_select(vecs, scores, k=2, lambda_mult=0.6)) == 2

    def test_empty_candidates(self):
        assert mmr_select(np.zeros((0, 3)), np.zeros(0), k=5) == []


class TestRetriever:
    def test_returns_ranked_chunks(self, store, embedder):
        r = Retriever(embedder, store, top_k=3, use_mmr=False)
        hits = r.retrieve("net sales")
        assert [h.rank for h in hits] == [0, 1, 2]
        assert hits[0].retriever == "dense"

    def test_mmr_path_is_labelled(self, store, embedder):
        r = Retriever(embedder, store, top_k=3, fetch_k=5, use_mmr=True)
        hits = r.retrieve("net sales")
        assert all(h.retriever == "mmr" for h in hits)
        assert all("mmr_penalty" in h.debug for h in hits)

    def test_source_filter(self, store, embedder):
        r = Retriever(embedder, store, top_k=5, use_mmr=False)
        assert r.retrieve("net sales", source_filter=["NOPE"]) == []
        assert r.retrieve("net sales", source_filter=["TEST"])

    def test_min_score_filters(self, store, embedder):
        r = Retriever(embedder, store, top_k=5, use_mmr=False, min_score=1.5)
        assert r.retrieve("net sales") == []


class TestMetrics:
    def test_recall_is_hit_rate(self):
        assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
        assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
        # Multi-relevant: one hit is enough for the hit-rate form.
        assert recall_at_k(["a", "b"], {"b", "z"}, 2) == 1.0

    def test_coverage_recall_is_fraction_of_set(self):
        assert coverage_recall_at_k(["a", "b"], {"a", "b"}, 2) == 1.0
        assert coverage_recall_at_k(["a", "x"], {"a", "b"}, 2) == 0.5

    def test_precision(self):
        assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5

    def test_mrr_uses_first_relevant_rank(self):
        assert mrr_at_k(["a", "b", "c"], {"a"}, 3) == 1.0
        assert mrr_at_k(["a", "b", "c"], {"b"}, 3) == 0.5
        assert mrr_at_k(["a", "b", "c"], {"c"}, 3) == pytest.approx(1 / 3)
        assert mrr_at_k(["a", "b", "c"], {"z"}, 3) == 0.0

    def test_ndcg_perfect_ranking_is_one(self):
        assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)

    def test_ndcg_idcg_capped_at_k(self):
        # 5 relevant docs but only 2 slots: filling both slots is perfect.
        assert ndcg_at_k(["a", "b"], {"a", "b", "c", "d", "e"}, 2) == pytest.approx(1.0)

    def test_ndcg_rewards_earlier_hits(self):
        assert ndcg_at_k(["a", "z"], {"a"}, 2) > ndcg_at_k(["z", "a"], {"a"}, 2)

    def test_empty_relevant_set_scores_zero(self):
        assert recall_at_k(["a"], set(), 1) == 0.0
        assert ndcg_at_k(["a"], set(), 1) == 0.0

    def test_bootstrap_ci_brackets_mean(self):
        values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        lo, hi = bootstrap_ci(values, samples=500, seed=1)
        assert lo <= sum(values) / len(values) <= hi

    def test_bootstrap_ci_is_deterministic(self):
        v = [1.0, 0.0, 1.0]
        assert bootstrap_ci(v, samples=200, seed=3) == bootstrap_ci(v, samples=200, seed=3)
