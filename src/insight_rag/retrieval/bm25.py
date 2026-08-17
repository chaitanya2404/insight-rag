"""BM25 lexical retrieval, to sit alongside the dense retriever.

Dense embeddings are good at paraphrase and bad at exactness. A 10-K question is frequently about
a specific string — a ticker, "Item 1A", "goodwill impairment", a line item that appears verbatim
in one table and nowhere else. Cosine similarity over a sentence embedding will happily rank a
passage that is *about* the same topic above the passage that literally contains the term, because
the embedding has no notion of "this exact token must appear".

BM25 has the opposite failure mode: it cannot match a paraphrase at all. Neither is sufficient
alone, which is the argument for fusing them rather than picking one.

Implemented directly rather than pulled from a library. It is roughly eighty lines, it removes a
dependency, and the two parameters below are choices worth being able to defend rather than
inherit.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

#: Term-frequency saturation. Above this, additional occurrences of a term add almost nothing —
#: a passage mentioning "revenue" twenty times is not twenty times more relevant than one
#: mentioning it twice. 1.2 is the long-standing default from the TREC experiments and behaves
#: well on prose; higher values suit short, keyword-like documents.
K1 = 1.2

#: Length normalisation. 0 ignores document length entirely, 1 fully normalises. 10-K chunks vary
#: from short table rows to dense paragraphs, so partial normalisation at 0.75 stops long chunks
#: dominating purely by having more chances to contain the term.
B = 0.75

#: Tokens shorter than this carry no retrieval signal in financial prose and inflate the index.
MIN_TOKEN_LENGTH = 2

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping internal dots.

    The dot matters: ``10.5`` and ``1a`` are single tokens in a filing, and splitting them turns a
    precise query into a vague one. Deliberately not stemmed — "operating" and "operations" mean
    different things in a financial statement, and conflating them is a silent recall win bought
    with a precision loss nobody measures.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= MIN_TOKEN_LENGTH]


@dataclass
class BM25Index:
    """An in-memory inverted index over chunk text."""

    doc_ids: list[str] = field(default_factory=list)
    doc_len: list[int] = field(default_factory=list)
    term_freqs: list[Counter] = field(default_factory=list)
    doc_freq: Counter = field(default_factory=Counter)
    avg_doc_len: float = 0.0

    @classmethod
    def build(cls, doc_ids: Sequence[str], texts: Sequence[str]) -> BM25Index:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must be the same length")

        index = cls(doc_ids=list(doc_ids))
        for text in texts:
            tokens = tokenize(text)
            counts = Counter(tokens)
            index.term_freqs.append(counts)
            index.doc_len.append(len(tokens))
            # Document frequency counts documents, not occurrences — hence the keys().
            index.doc_freq.update(counts.keys())

        index.avg_doc_len = (sum(index.doc_len) / len(index.doc_len)) if index.doc_len else 0.0
        return index

    def __len__(self) -> int:
        return len(self.doc_ids)

    def _idf(self, term: str) -> float:
        """Robertson-Sparck-Jones IDF with the +0.5 smoothing.

        The ``1.0 +`` inside the log keeps this non-negative. Without it, a term appearing in more
        than half the corpus gets a negative weight, and a passage is then *penalised* for
        containing a word the user asked for — indefensible when explaining a ranking to someone
        who typed that word deliberately.
        """
        n = len(self.doc_ids)
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k document ids by BM25 score, highest first."""
        query_terms = tokenize(query)
        if not query_terms or not self.doc_ids:
            return []

        idf_cache = {term: self._idf(term) for term in set(query_terms)}
        scores: list[tuple[str, float]] = []

        for i, counts in enumerate(self.term_freqs):
            length = self.doc_len[i]
            score = 0.0
            for term in query_terms:
                freq = counts.get(term)
                if not freq:
                    continue
                # Standard BM25: saturating term frequency, length-normalised, weighted by IDF.
                denominator = freq + K1 * (
                    1 - B + B * (length / self.avg_doc_len if self.avg_doc_len else 1.0)
                )
                score += idf_cache[term] * (freq * (K1 + 1)) / denominator
            if score > 0:
                scores.append((self.doc_ids[i], score))

        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:k]


#: Rank-fusion constant. Damps the influence of the very top ranks so one retriever cannot
#: dominate purely by being confident. 60 is the value from the original RRF paper and is not
#: sensitive enough to be worth tuning on a gold set this size — claiming otherwise would be
#: fitting noise.
RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[str]],
    k: int,
    *,
    rrf_k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse several ranked lists by reciprocal rank.

    RRF rather than a weighted score blend, because dense cosine similarity and BM25 scores live
    on entirely different and unbounded scales. Normalising them into comparability requires
    picking a scaling that is itself a tuned parameter; ranks are directly comparable and need no
    such choice. It also degrades gracefully — a retriever that returns nothing simply contributes
    nothing, instead of dragging a blended score toward zero.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return ordered[:k]
