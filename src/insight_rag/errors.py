"""Error hierarchy. Every error carries an exit code and an actionable remediation.

Library layers raise these; only the CLI boundary catches them, prints
`error: ... / hint: ...` to stderr, and exits with `.exit_code`.
"""

from __future__ import annotations


class InsightRagError(Exception):
    """Base class. Subclasses set exit_code and remediation."""

    exit_code: int = 1
    remediation: str = "See the README for setup instructions."


class ConfigError(InsightRagError):
    exit_code = 2
    remediation = "Check configs/default.yaml and any INSIGHT_RAG_* environment variables."


class MissingCredentialsError(InsightRagError):
    exit_code = 3
    remediation = (
        "export ANTHROPIC_API_KEY=sk-ant-...   "
        "Retrieval and evaluation work without it - try `insight-rag search \"...\"` "
        "or `insight-rag eval`."
    )


class IndexNotFoundError(InsightRagError):
    exit_code = 4
    remediation = "Build the index first: `insight-rag ingest`."


class IndexStaleError(InsightRagError):
    exit_code = 4
    remediation = (
        "The index was built with different settings. Rebuild it: "
        "`insight-rag ingest --rebuild`."
    )


class GoldSetStaleError(InsightRagError):
    exit_code = 4
    remediation = (
        "The gold set's labels are chunk ids from a different index build. "
        "Regenerate it against the current index: `python scripts/build_gold_set.py`."
    )


class CorpusEmptyError(InsightRagError):
    exit_code = 5
    remediation = "Download the corpus first: `python scripts/fetch_corpus.py`."


class EmbeddingError(InsightRagError):
    exit_code = 1
    remediation = (
        "The embedding model could not be loaded. Check your network connection, or "
        "pre-download it with `python -c \"from sentence_transformers import "
        "SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')\"`."
    )


class RetrievalError(InsightRagError):
    exit_code = 1
    remediation = "Verify the index exists and matches the configured embedding model."


class GenerationError(InsightRagError):
    exit_code = 1
    remediation = "Retry the request. If it persists, check https://status.anthropic.com."
