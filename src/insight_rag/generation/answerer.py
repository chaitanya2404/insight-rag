"""Claude generation step.

The `anthropic` import is deferred into the functions that need it, so the
entire retrieval and evaluation path imports and runs even if the SDK is
absent. That makes "retrieval works without a key" a structural property
rather than a promise in the README.

Request shape is fixed by the model's constraints:
  * model            claude-opus-5
  * thinking         {"type": "adaptive"} - on by default on this model
  * output_config    {"effort": ..., "format": {json_schema}}
  * NEVER temperature / top_p / top_k  (removed on this model - 400)
  * NEVER budget_tokens                 (removed on this model - 400)
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from typing import Any

from ..errors import GenerationError, MissingCredentialsError
from ..types import Answer, Citation, RetrievedChunk, TokenUsage
from .prompt import ANSWER_SCHEMA, SYSTEM_PROMPT, render_context
from .verify import verify

log = logging.getLogger(__name__)


def credentials_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def require_credentials() -> None:
    if not credentials_present():
        raise MissingCredentialsError(
            "ANTHROPIC_API_KEY is not set, so answer generation is unavailable."
        )


def build_client(async_client: bool = False) -> Any:
    require_credentials()
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise GenerationError(
            "the `anthropic` package is not installed; run `pip install -r requirements.txt`"
        ) from exc
    cls = anthropic.AsyncAnthropic if async_client else anthropic.Anthropic
    return cls(timeout=60.0, max_retries=2)


def build_request(
    question: str,
    contexts: Sequence[RetrievedChunk],
    model: str,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    """Assemble request kwargs.

    Kept as a separate pure function so a test can assert the forbidden
    sampling parameters never appear, without making a network call.
    """
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": render_context(contexts, question)}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
    }


def parse_response(response: Any) -> dict[str, Any]:
    """Extract the structured payload, checking stop_reason FIRST.

    A refusal returns HTTP 200 with empty or partial content, so indexing
    content[0] unconditionally is a real bug, not a theoretical one. Likewise
    a max_tokens stop truncates the JSON mid-object and schema conformance is
    not guaranteed.
    """
    stop = getattr(response, "stop_reason", None)

    if stop == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise GenerationError(
            f"the model declined this request (refusal category: {category or 'unspecified'})"
        )

    if stop == "max_tokens":
        raise GenerationError(
            "the answer was truncated before it was complete (hit max_tokens); "
            "raise generation.max_tokens and retry"
        )

    text = next(
        (block.text for block in getattr(response, "content", []) if block.type == "text"),
        None,
    )
    if not text:
        raise GenerationError(f"model returned no text content (stop_reason={stop})")

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"model returned malformed JSON: {exc}") from exc


def _usage(response: Any) -> TokenUsage:
    u = getattr(response, "usage", None)
    if u is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


def assemble_answer(
    question: str,
    payload: dict[str, Any],
    contexts: Sequence[RetrievedChunk],
    response: Any,
    model: str,
    latency_ms: int,
    run_guard: bool = True,
) -> Answer:
    """Turn a parsed payload into a verified Answer. No I/O - unit-testable."""
    raw_citations = [
        Citation(
            chunk_id=str(c.get("chunk_id", "")),
            claim=str(c.get("claim", "")),
            quote=str(c.get("quote", "")),
        )
        for c in payload.get("citations", [])
    ]
    answer_text = str(payload.get("answer", ""))
    sufficient = bool(payload.get("sufficient_context", False))

    groundedness = None
    citations = raw_citations
    if run_guard:
        groundedness, citations = verify(answer_text, raw_citations, contexts)

    # Server-side consistency override. An uncited "complete" answer is by
    # definition ungrounded, whatever the model claimed about itself.
    if sufficient and not citations:
        sufficient = False
        if groundedness is not None:
            groundedness = type(groundedness)(
                status=groundedness.status,
                quote_match_rate=groundedness.quote_match_rate,
                uncited_sentence_ratio=groundedness.uncited_sentence_ratio,
                unknown_chunk_ids=groundedness.unknown_chunk_ids,
                unsupported_quotes=groundedness.unsupported_quotes,
                notes=groundedness.notes
                + ("sufficient_context forced to false: answer cited nothing",),
            )

    return Answer(
        question=question,
        text=answer_text,
        sufficient_context=sufficient,
        citations=tuple(citations),
        contexts=tuple(contexts),
        model=model,
        usage=_usage(response),
        latency_ms=latency_ms,
        groundedness=groundedness,
    )


def answer_question(
    question: str,
    contexts: Sequence[RetrievedChunk],
    model: str = "claude-opus-5",
    max_tokens: int = 2000,
    effort: str = "low",
    client: Any = None,
    run_guard: bool = True,
) -> Answer:
    """Full generation step. Requires a credential unless `client` is injected."""
    if not contexts:
        # Pre-flight: don't spend a model call to be told there was nothing to
        # read. This is also the most common cause of a bad RAG answer.
        return Answer(
            question=question,
            text="No indexed material matched this question.",
            sufficient_context=False,
            citations=(),
            contexts=(),
            model=model,
            usage=TokenUsage(),
            latency_ms=0,
            groundedness=None,
        )

    if client is None:
        client = build_client()

    request = build_request(question, contexts, model, max_tokens, effort)
    started = time.perf_counter()
    try:
        response = client.messages.create(**request)
    except Exception as exc:
        if isinstance(exc, (GenerationError, MissingCredentialsError)):
            raise
        raise GenerationError(f"Anthropic request failed: {exc}") from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    payload = parse_response(response)
    answer = assemble_answer(
        question, payload, contexts, response, model, latency_ms, run_guard
    )

    log.info(
        "generate.complete model=%s input_tokens=%d output_tokens=%d "
        "citations=%d grounded=%s ms=%d",
        model,
        answer.usage.input_tokens,
        answer.usage.output_tokens,
        len(answer.citations),
        answer.groundedness.status if answer.groundedness else "n/a",
        latency_ms,
    )
    return answer
