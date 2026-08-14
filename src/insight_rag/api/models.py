"""Pydantic request/response models for the HTTP surface.

Note the deliberate split between `RawCitation` (three fields, what the model
returns) and `Citation` (enriched with source/locator/verification, what the
API returns). The model must never be asked to produce `source`, `locator`, or
`verified` - those are facts the server already knows from `chunk_id`, so
asking for them would be both wasted tokens and a new hallucination surface.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChunkOut(BaseModel):
    chunk_id: str
    text: str
    source: str
    locator: str | None = None
    company: str
    ticker: str
    fiscal_year: int
    item: str
    source_url: str
    score: float
    rank: int = Field(ge=1)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    estimated_cost_usd: float = 0.0


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ------------------------------- requests ---------------------------------- #


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float | None = None
    source_filter: list[str] | None = Field(
        default=None, description="Restrict to these tickers, e.g. ['AAPL','MSFT']"
    )


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: list[str] | None = None
    max_tokens: int = Field(default=2000, ge=256, le=8000)
    verify: bool = True


# ------------------------------- responses --------------------------------- #


class SearchResponse(BaseModel):
    query: str
    results: list[ChunkOut]
    retriever: str
    took_ms: float


class CitationOut(BaseModel):
    chunk_id: str
    claim: str
    quote: str
    source: str | None = None
    locator: str | None = None
    verified: bool | None = None
    match_score: float | None = Field(default=None, ge=0.0, le=1.0)


class GroundednessOut(BaseModel):
    status: Literal["ok", "warn", "fail"]
    quote_match_rate: float = Field(ge=0.0, le=1.0)
    uncited_sentence_ratio: float = Field(ge=0.0, le=1.0)
    unknown_chunk_ids: list[str] = []
    unsupported_quotes: list[str] = []
    notes: list[str] = []


class QueryResponse(BaseModel):
    """`retrieved` is returned alongside `answer` on purpose: the caller can
    always inspect what the model was given, which makes the API
    self-debugging and lets a UI show sources even when the answer is a
    refusal."""

    query: str
    answer: str
    sufficient_context: bool
    citations: list[CitationOut]
    retrieved: list[ChunkOut]
    groundedness: GroundednessOut | None = None
    model: str
    usage: Usage
    took_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    version: str
    model: str
    index_loaded: bool
    chunk_count: int
    embedding_model: str
    generation_enabled: bool


class ReadyResponse(BaseModel):
    ready: Literal[True]
