"""Config precedence, secret hygiene, error contract, and the HTTP surface.

The API tests use dependency_overrides with a fake retriever, so no model
loads and no index is needed.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from insight_rag.config import Config, load_config
from insight_rag.errors import (
    ConfigError,
    CorpusEmptyError,
    IndexNotFoundError,
    IndexStaleError,
    InsightRagError,
    MissingCredentialsError,
)
from insight_rag.types import RetrievedChunk


class TestConfigPrecedence:
    def test_defaults(self):
        cfg = Config()
        assert cfg.chunking.size_tokens == 256
        assert cfg.embedding.model_id == "sentence-transformers/all-MiniLM-L6-v2"

    def test_yaml_overrides_defaults(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("retrieval:\n  top_k: 11\n")
        assert load_config(p).retrieval.top_k == 11

    def test_env_overrides_yaml(self, tmp_path, monkeypatch):
        p = tmp_path / "c.yaml"
        p.write_text("retrieval:\n  top_k: 11\n")
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__TOP_K", "22")
        assert load_config(p).retrieval.top_k == 22

    def test_explicit_override_wins(self, tmp_path, monkeypatch):
        p = tmp_path / "c.yaml"
        p.write_text("retrieval:\n  top_k: 11\n")
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__TOP_K", "22")
        cfg = load_config(p, overrides={"retrieval": {"top_k": 33}})
        assert cfg.retrieval.top_k == 33

    def test_env_string_coerced_to_type(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__MMR_LAMBDA", "0.25")
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__USE_MMR", "true")
        cfg = load_config(tmp_path / "missing.yaml")
        assert cfg.retrieval.mmr_lambda == 0.25
        assert cfg.retrieval.use_mmr is True

    def test_optional_field_coerced_from_env(self, tmp_path, monkeypatch):
        # min_score defaults to None, so there is no current value to infer a
        # type from; the declared `float | None` is the only reliable target.
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__MIN_SCORE", "0.4")
        assert load_config(tmp_path / "missing.yaml").retrieval.min_score == 0.4

    def test_optional_field_accepts_null_from_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__MIN_SCORE", "none")
        assert load_config(tmp_path / "missing.yaml").retrieval.min_score is None

    def test_int_tuple_env_override_yields_ints(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INSIGHT_RAG_EVAL__KS", "1,3")
        assert load_config(tmp_path / "missing.yaml").eval.ks == (1, 3)

    def test_uncoercible_value_is_a_config_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INSIGHT_RAG_RETRIEVAL__TOP_K", "abc")
        with pytest.raises(ConfigError, match="invalid value for 'retrieval.top_k'"):
            load_config(tmp_path / "missing.yaml")

    def test_unknown_key_is_rejected(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("retrieval:\n  nonsense: 1\n")
        with pytest.raises(ConfigError, match="unknown key"):
            load_config(p)

    def test_unknown_section_is_rejected(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("nope:\n  a: 1\n")
        with pytest.raises(ConfigError, match="unknown config section"):
            load_config(p)


class TestSecretHygiene:
    def test_api_key_in_yaml_is_a_hard_error(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("anthropic_api_key: sk-ant-secret\n")
        with pytest.raises(ConfigError, match="never appear in a config file"):
            load_config(p)

    def test_redacted_never_contains_the_value(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-supersecret")
        rendered = repr(Config().redacted())
        assert "supersecret" not in rendered
        assert "'anthropic_api_key': 'set'" in rendered

    def test_reports_missing(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        assert Config().redacted()["anthropic_api_key"] == "MISSING"


class TestErrorContract:
    @pytest.mark.parametrize(
        "cls,code",
        [
            (ConfigError, 2),
            (MissingCredentialsError, 3),
            (IndexNotFoundError, 4),
            (IndexStaleError, 4),
            (CorpusEmptyError, 5),
        ],
    )
    def test_exit_codes(self, cls, code):
        assert cls("x").exit_code == code

    def test_every_error_has_remediation(self):
        for cls in InsightRagError.__subclasses__():
            assert cls.remediation.strip(), f"{cls.__name__} has no remediation"


# ------------------------------- HTTP surface ------------------------------- #


class FakeRetriever:
    """Stands in for the real one so no model loads in tests."""

    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, question, top_k=5, use_mmr=None, source_filter=None):
        hits = self.store.search(self.embedder.embed_query(question), top_k)
        if source_filter:
            allowed = {s.upper() for s in source_filter}
            hits = [(c, s) for c, s in hits if c.ticker.upper() in allowed]
        return [
            RetrievedChunk(chunk=c, score=float(s), rank=i)
            for i, (c, s) in enumerate(hits)
        ]


@pytest.fixture
def client(store, embedder, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    from insight_rag.api.app import app, get_retriever

    fake = FakeRetriever(store, embedder)
    app.dependency_overrides[get_retriever] = lambda: fake
    with TestClient(app) as c:
        c.app.state.ready = True
        yield c
    app.dependency_overrides.clear()


class TestHealthAndReady:
    def test_health_is_always_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["generation_enabled"] is False

    def test_ready_returns_200_when_loaded(self, client):
        assert client.get("/ready").json() == {"ready": True}


class TestSearchEndpoint:
    def test_returns_ranked_results_without_a_key(self, client):
        r = client.post("/search", json={"query": "net sales", "top_k": 3})
        assert r.status_code == 200
        body = r.json()
        assert len(body["results"]) == 3
        assert [c["rank"] for c in body["results"]] == [1, 2, 3]
        assert body["took_ms"] >= 0

    def test_source_filter(self, client):
        r = client.post("/search", json={"query": "net sales", "source_filter": ["NOPE"]})
        assert r.json()["results"] == []

    def test_empty_query_is_422_with_error_envelope(self, client):
        r = client.post("/search", json={"query": ""})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "validation_error"

    def test_top_k_over_limit_rejected(self, client):
        assert client.post("/search", json={"query": "x", "top_k": 999}).status_code == 422


class TestChunkEndpoint:
    def test_fetch_by_id(self, client):
        r = client.get("/chunks/TEST-2024::0001")
        assert r.status_code == 200
        assert r.json()["chunk_id"] == "TEST-2024::0001"

    def test_unknown_id_is_404(self, client):
        r = client.get("/chunks/does-not-exist")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "chunk_not_found"


class TestQueryDegradation:
    def test_query_without_key_is_503_not_a_crash(self, client):
        r = client.post("/query", json={"query": "What were net sales?"})
        assert r.status_code == 503
        body = r.json()
        assert body["error"]["code"] == "generation_unavailable"
        # The message must tell the caller what still works.
        assert "search" in body["error"]["message"].lower()
