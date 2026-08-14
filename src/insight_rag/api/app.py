"""FastAPI service.

The index and embedding model load exactly once, in the `lifespan` context
manager, and live on `app.state`. Endpoints reach them through `Depends()`
providers so tests can override them with fakes - a module-level global could
not be overridden and would force every test to load a real encoder.

Two deliberate choices:

* `/search` requires NO API key. Anyone can clone the repo and get real output
  with no credential and no billing account. It is also the honest engineering
  boundary: retrieval quality and generation quality are separately
  measurable, so they are separately exposed.
* `/health` vs `/ready` are split because they answer different questions -
  liveness (should the orchestrator restart me?) vs readiness (should the load
  balancer route to me?). With a multi-second model load at boot, collapsing
  them means either failing health checks during warm-up or routing traffic to
  a server whose index isn't loaded.

`search` and `get_chunk` are declared `def`, not `async def`, on purpose:
FastAPI runs sync endpoints in a threadpool, which is where blocking CPU work
like a sentence-transformer forward pass belongs. Calling `encode()` inside an
`async def` would stall the event loop for every concurrent request.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..config import load_config
from ..types import RetrievedChunk
from .models import (
    ChunkOut,
    CitationOut,
    ErrorResponse,
    GroundednessOut,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    SearchRequest,
    SearchResponse,
    Usage,
)

log = logging.getLogger(__name__)

VERSION = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup: expensive, blocking, exactly once per process ----
    cfg = load_config()
    app.state.config = cfg
    app.state.ready = False
    app.state.retriever = None
    app.state.manifest = None

    try:
        from ..indexing.pipeline import load_index, make_embedder
        from ..retrieval.retriever import Retriever

        started = time.perf_counter()
        store, manifest = load_index(cfg)
        embedder = make_embedder(cfg)
        app.state.retriever = Retriever(
            embedder,
            store,
            top_k=cfg.retrieval.top_k,
            fetch_k=cfg.retrieval.fetch_k,
            mmr_lambda=cfg.retrieval.mmr_lambda,
            use_mmr=cfg.retrieval.use_mmr,
            min_score=cfg.retrieval.min_score,
        )
        app.state.manifest = manifest
        app.state.ready = True
        log.info(
            "api.ready chunks=%d seconds=%.1f",
            manifest.num_chunks,
            time.perf_counter() - started,
        )
    except Exception as exc:
        # Boot without an index rather than crash-looping: /health still
        # answers and reports index_loaded=false, which is far easier to
        # diagnose than a container that will not start.
        log.error("api.startup_failed %s: %s", type(exc).__name__, exc)

    yield

    # ---- shutdown ----
    app.state.ready = False


app = FastAPI(
    title="insight-rag",
    version=VERSION,
    description="Retrieval-augmented QA over SEC 10-K filings.",
    lifespan=lifespan,
)


# ------------------------------ error envelope ----------------------------- #


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message}}
    )


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Override FastAPI's bare {"detail": [...]} so 422 matches every other error."""
    return _error(422, "validation_error", str(exc.errors()))


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    headers = {"Retry-After": "5"} if exc.status == 503 else None
    resp = _error(exc.status, exc.code, exc.message)
    if headers:
        resp.headers.update(headers)
    return resp


# -------------------------------- providers -------------------------------- #


def get_retriever(request: Request):
    if not getattr(request.app.state, "ready", False) or request.app.state.retriever is None:
        raise ServiceError(
            503, "not_ready", "index or embedding model is not loaded yet"
        )
    return request.app.state.retriever


def get_config(request: Request):
    return request.app.state.config


# -------------------------------- endpoints -------------------------------- #


def _to_chunk_out(rc: RetrievedChunk) -> ChunkOut:
    return ChunkOut(
        chunk_id=rc.chunk.chunk_id,
        text=rc.chunk.text,
        source=f"{rc.chunk.company} FY{rc.chunk.fiscal_year} 10-K",
        locator=rc.chunk.locator,
        company=rc.chunk.company,
        ticker=rc.chunk.ticker,
        fiscal_year=rc.chunk.fiscal_year,
        item=rc.chunk.item,
        source_url=rc.chunk.source_url,
        score=round(rc.score, 4),
        rank=rc.rank + 1,
    )


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """200 always while the process is alive. Never touches the index."""
    cfg = getattr(request.app.state, "config", None) or load_config()
    manifest = getattr(request.app.state, "manifest", None)
    return HealthResponse(
        status="ok",
        version=VERSION,
        model=cfg.generation.model,
        index_loaded=manifest is not None,
        chunk_count=manifest.num_chunks if manifest else 0,
        embedding_model=manifest.embedding_model if manifest else cfg.embedding.model_id,
        generation_enabled=cfg.generation_enabled(),
    )


@app.get("/ready", response_model=ReadyResponse, responses={503: {"model": ErrorResponse}})
async def ready(request: Request) -> ReadyResponse:
    if not getattr(request.app.state, "ready", False):
        raise ServiceError(503, "not_ready", "index or embedding model is not loaded yet")
    return ReadyResponse(ready=True)


@app.post(
    "/search",
    response_model=SearchResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def search(req: SearchRequest, retriever=Depends(get_retriever)) -> SearchResponse:
    """Retrieval only. No ANTHROPIC_API_KEY required.

    `def`, not `async def`: the encoder forward pass is blocking CPU work and
    FastAPI runs sync endpoints in a threadpool.
    """
    started = time.perf_counter()
    hits = retriever.retrieve(
        req.query, top_k=req.top_k, source_filter=req.source_filter
    )
    if req.min_score is not None:
        hits = [h for h in hits if h.score >= req.min_score]
    return SearchResponse(
        query=req.query,
        results=[_to_chunk_out(h) for h in hits],
        retriever=f"{retriever.embedder.model_id} + numpy-cosine",
        took_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@app.get("/chunks/{chunk_id}", responses={404: {"model": ErrorResponse}})
def get_chunk(chunk_id: str, retriever=Depends(get_retriever)) -> ChunkOut:
    """Makes citations clickable: expand a chunk_id into its full source text."""
    chunk = retriever.store.get(chunk_id)
    if chunk is None:
        raise ServiceError(404, "chunk_not_found", f"no chunk with id {chunk_id!r}")
    return _to_chunk_out(RetrievedChunk(chunk=chunk, score=1.0, rank=0))


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def query(
    req: QueryRequest, retriever=Depends(get_retriever), cfg=Depends(get_config)
) -> QueryResponse:
    """Full RAG. Requires a credential; 503 `generation_unavailable` without one.

    503 rather than 500 or 401 is deliberate: the service is functioning, one
    capability is unconfigured, and /search still works.
    """
    import anyio

    from ..errors import GenerationError, MissingCredentialsError
    from ..generation.answerer import answer_question, credentials_present

    if not credentials_present():
        raise ServiceError(
            503,
            "generation_unavailable",
            "ANTHROPIC_API_KEY is not configured on the server. "
            "POST /search for retrieval-only results, which needs no credential.",
        )

    started = time.perf_counter()
    # Encoder work is blocking: keep it off the event loop.
    hits = await anyio.to_thread.run_sync(
        lambda: retriever.retrieve(
            req.query, top_k=req.top_k, source_filter=req.source_filter
        )
    )

    try:
        answer = await anyio.to_thread.run_sync(
            lambda: answer_question(
                req.query,
                hits,
                model=cfg.generation.model,
                max_tokens=req.max_tokens,
                effort=cfg.generation.effort,
                run_guard=req.verify,
            )
        )
    except MissingCredentialsError as exc:
        raise ServiceError(503, "generation_unavailable", str(exc)) from exc
    except GenerationError as exc:
        raise ServiceError(502, "upstream_error", str(exc)) from exc

    g = answer.groundedness
    return QueryResponse(
        query=req.query,
        answer=answer.text,
        sufficient_context=answer.sufficient_context,
        citations=[
            CitationOut(
                chunk_id=c.chunk_id,
                claim=c.claim,
                quote=c.quote,
                source=c.source,
                locator=c.locator,
                verified=c.verified,
                match_score=c.match_score,
            )
            for c in answer.citations
        ],
        retrieved=[_to_chunk_out(rc) for rc in answer.contexts],
        groundedness=(
            GroundednessOut(
                status=g.status,
                quote_match_rate=g.quote_match_rate,
                uncited_sentence_ratio=g.uncited_sentence_ratio,
                unknown_chunk_ids=list(g.unknown_chunk_ids),
                unsupported_quotes=list(g.unsupported_quotes),
                notes=list(g.notes),
            )
            if g
            else None
        ),
        model=answer.model,
        usage=Usage(
            input_tokens=answer.usage.input_tokens,
            output_tokens=answer.usage.output_tokens,
            cache_read_input_tokens=answer.usage.cache_read_input_tokens,
            estimated_cost_usd=round(
                answer.usage.cost_usd(
                    cfg.generation.input_price_per_mtok,
                    cfg.generation.output_price_per_mtok,
                ),
                6,
            ),
        ),
        took_ms=round((time.perf_counter() - started) * 1000, 2),
    )
