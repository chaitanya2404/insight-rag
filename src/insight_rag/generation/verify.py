"""The hallucination guard: three layers, and honest limits.

Pure function, no I/O, no model call - so it is fully unit-testable and costs
single-digit milliseconds.

  Layer 1  referential integrity  - does every cited chunk_id exist?
  Layer 2  quote provenance       - does every quote actually appear in the
                                    chunk it claims?
  Layer 3  answer coverage        - are there assertions with no citation?
                                    (heuristic; reported, never enforced)

WHAT THIS CATCHES: fabricated chunk ids; fabricated quotes (the highest-value
case - a model inventing a plausible passage fails layer 2 immediately);
answers that assert things with no citation at all; dropped citations.

WHAT IT CANNOT CATCH, stated plainly:
  * Correct quote, overreaching claim. The model quotes "leave accrues at 1.25
    days/month" accurately and concludes "so you get 20 days a year" -
    arithmetic the source never performed. Substring matching verifies
    PROVENANCE, never ENTAILMENT. This is the largest gap.
  * Quote-stuffing: a long, safely-copied quote attached to an unrelated claim.
  * Omission and cherry-picking: every sentence supported, the overall answer
    misleading because a contradicting excerpt was ignored.
  * Retrieval failure: if the retrieved chunks are wrong, a perfectly grounded
    answer is confidently wrong. Groundedness measures faithfulness to the
    sources, never correctness OF the sources.
  * Derived numbers: any figure computed rather than copied has no quote to
    match against.

Closing the layer-2 gap needs NLI entailment or an LLM judge; both are
documented in the README as the next step rather than shipped, because either
doubles startup RAM or per-query cost.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Sequence

from ..types import Citation, Groundedness, RetrievedChunk
from .prompt import sanitize

# Tuned by inspection, not by data - see README's honest-limitations section.
FUZZY_ACCEPT = 0.90
CLAIM_OVERLAP_ACCEPT = 0.5
UNCITED_WARN_RATIO = 0.34

_SMART = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", " ": " ",
}


def normalize(text: str) -> str:
    """NFKC, smart punctuation to ASCII, whitespace collapsed, casefolded.

    Models routinely reflow whitespace and convert quotes when copying. A naive
    `quote in chunk.text` produces a false-positive rate high enough to make the
    whole signal useless, so both sides are normalised before comparison.
    """
    text = unicodedata.normalize("NFKC", text)
    for bad, good in _SMART.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip().casefold()


def quote_match_score(quote: str, chunk_text: str) -> float:
    """1.0 for an exact (normalised) substring, else best fuzzy window ratio."""
    nq, nc = normalize(quote), normalize(chunk_text)
    if not nq:
        return 0.0
    if nq in nc:
        return 1.0

    # Fast path missed; slide a window of the quote's length. Gated behind the
    # substring check because SequenceMatcher is O(len(chunk) * len(quote)).
    if len(nq) > len(nc):
        return difflib.SequenceMatcher(None, nq, nc).ratio()

    best = 0.0
    step = max(1, len(nq) // 4)
    for start in range(0, len(nc) - len(nq) + 1, step):
        window = nc[start : start + len(nq)]
        ratio = difflib.SequenceMatcher(None, nq, window).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.99:
                break
    return best


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "these", "those", "as", "at", "by", "from", "has", "have", "had", "not",
}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.casefold()) if w not in _STOPWORDS}


def uncited_sentence_ratio(answer: str, claims: Sequence[str]) -> float:
    """Fraction of answer sentences not covered by any citation claim.

    Deliberately weak: token overlap is a poor proxy for support. Reported as a
    number, never used to block on its own.
    """
    sentences = [s.strip() for s in _SENTENCE_RE.split(answer) if s.strip()]
    eligible = [s for s in sentences if len(_content_words(s)) >= 3]
    if not eligible:
        return 0.0

    claim_sets = [_content_words(c) for c in claims if c.strip()]
    uncited = 0
    for sentence in eligible:
        words = _content_words(sentence)
        best = 0.0
        for cw in claim_sets:
            if not cw or not words:
                continue
            inter = len(words & cw)
            if inter:
                precision = inter / len(words)
                recall = inter / len(cw)
                f1 = 2 * precision * recall / (precision + recall)
                best = max(best, f1)
        if best < CLAIM_OVERLAP_ACCEPT:
            uncited += 1
    return uncited / len(eligible)


def verify(
    answer_text: str,
    citations: Sequence[Citation],
    contexts: Sequence[RetrievedChunk],
) -> tuple[Groundedness, list[Citation]]:
    """Run all three layers. Returns the verdict and citations enriched in place."""
    by_id = {rc.chunk.chunk_id: rc.chunk for rc in contexts}

    unknown: list[str] = []
    unsupported: list[str] = []
    enriched: list[Citation] = []
    passing = 0

    for cite in citations:
        chunk = by_id.get(cite.chunk_id)
        if chunk is None:
            # Layer 1 failure: the model cited something it was never given.
            unknown.append(cite.chunk_id)
            enriched.append(
                Citation(
                    chunk_id=cite.chunk_id,
                    claim=cite.claim,
                    quote=cite.quote,
                    verified=False,
                    match_score=0.0,
                )
            )
            continue

        # Layer 2: verify against exactly the bytes the model saw.
        score = quote_match_score(cite.quote, sanitize(chunk.text))
        ok = score >= FUZZY_ACCEPT
        if ok:
            passing += 1
        else:
            unsupported.append(cite.quote[:120])

        enriched.append(
            Citation(
                chunk_id=cite.chunk_id,
                claim=cite.claim,
                quote=cite.quote,
                source=f"{chunk.company} FY{chunk.fiscal_year} 10-K",
                locator=chunk.locator,
                verified=ok,
                match_score=round(score, 4),
            )
        )

    total = len(citations)
    quote_rate = passing / total if total else 0.0
    uncited_ratio = uncited_sentence_ratio(answer_text, [c.claim for c in citations])

    notes: list[str] = []
    if total == 0:
        notes.append("answer contained no citations")

    if unknown or (total and quote_rate < 0.5):
        status = "fail"
    elif total == 0 or quote_rate < 1.0 or uncited_ratio > UNCITED_WARN_RATIO:
        status = "warn"
    else:
        status = "ok"

    return (
        Groundedness(
            status=status,
            quote_match_rate=round(quote_rate, 4),
            uncited_sentence_ratio=round(uncited_ratio, 4),
            unknown_chunk_ids=tuple(unknown),
            unsupported_quotes=tuple(unsupported),
            notes=tuple(notes),
        ),
        enriched,
    )
