# insight-rag

[![CI](https://github.com/chaitanya2404/insight-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/chaitanya2404/insight-rag/actions/workflows/ci.yml)

Retrieval-augmented question answering over **real SEC 10-K filings**, built to be
measured rather than demoed.

**Recall@5 0.61 [0.39–0.83] on a 22-question hand-labelled gold set; 10.7 ms p50
retrieval over 5,780 chunks; no API key needed to reproduce any of it.**

The retrieval and evaluation half runs entirely locally — no API key, no GPU, no
hosted vector database. Only the answer-generation step calls an LLM, and its
absence produces a clear error rather than a crash or a silently wrong answer.

Every number in this README was measured on this machine by the commands shown,
against the index fingerprinted `7c80f7b18ed706d8` and the run committed at
`evals/results/latest.json`. Nothing here is estimated or aspirational; where a
claim has no command behind it, it says so.

```bash
pip install -r requirements.txt    # includes `-e .`, which installs the CLI
export INSIGHT_RAG_CORPUS__USER_AGENT="your-name your@email.com"
python scripts/fetch_corpus.py     # 73.5 MB of filings from SEC EDGAR
insight-rag ingest                 # 5,780 chunks in ~33 s
insight-rag search "How does Apple describe single-source component risk?"
insight-rag eval --compare         # real metrics, no API key needed
```

---

## What this is, and what makes it different

Most portfolio RAG projects wire an embedder to an LLM and stop. The two
questions they never answer are *did it retrieve the right chunk* and *is the
citation real*. This project is built around those two questions:

| What | How it is done here |
|---|---|
| **Real corpus** | 19 SEC 10-K filings (73.5 MB of HTML) from 5 companies across 4 fiscal years, fetched live from EDGAR by a script. Nothing is committed or synthesised. |
| **Measured retrieval** | A 22-question gold set, hand-written against real chunks, with **multi-relevant labels** and bootstrap confidence intervals. |
| **Measured defaults** | The MMR-vs-dense ablation decides the shipped default, and it is re-run by `eval --compare` rather than quoted from memory — see below, including where the result is mixed. |
| **Verifiable citations** | The model returns a verbatim quote per claim, and a deterministic guard checks that the quote actually appears in the chunk it cites. |
| **Honest limits** | A section below states plainly what the groundedness score cannot catch, and where the numbers are weak. |

---

## Measured results

### Retrieval quality

`insight-rag eval --compare` against `evals/gold_set.json`, 22 questions
(18 answerable, 4 deliberately unanswerable), 5,780 chunks.
Brackets are 95% bootstrap confidence intervals over queries (1,000 resamples).
Full artifact: `evals/results/latest.json` (corpus fingerprint `7c80f7b18ed706d8`).

| Metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| **Recall@k** (hit rate) | 0.500 [0.28–0.72] | 0.500 [0.28–0.72] | **0.611** [0.39–0.83] | **0.722** [0.50–0.89] |
| **MRR@k** | 0.500 [0.28–0.72] | 0.500 [0.28–0.72] | 0.528 [0.29–0.74] | **0.542** [0.31–0.74] |
| **nDCG@k** | 0.500 [0.28–0.72] | 0.394 [0.20–0.58] | 0.384 [0.21–0.55] | 0.433 [0.26–0.59] |
| Precision@k | 0.500 [0.28–0.72] | 0.352 [0.17–0.54] | 0.322 [0.17–0.48] | 0.222 [0.13–0.31] |
| CoverageRecall@k | 0.113 [0.05–0.17] | 0.225 [0.11–0.35] | 0.324 [0.17–0.48] | 0.474 [0.29–0.65] |

Query latency: **p50 10.7 ms, p95 12.7 ms** in the committed run (embed +
brute-force cosine over 5,780 chunks, single CPU core; it moves by a few ms
between runs with machine load). Almost all of it is the MiniLM query encode —
the cosine scan itself is 0.035 ms, see the architecture section.

Reproducible, and scripted rather than asserted:
`python scripts/check_reproducible.py` rebuilds the index and compares the
sha256 of `vectors.npy` before and after (identical), then runs the eval three
times and compares the metric payloads (identical).

**Read these numbers honestly.** The confidence intervals are wide because 18
answerable questions is a small sample — on this set, differences under about
15 points are not distinguishable from noise. Absolute scores are also lower
than a Wikipedia demo would show, and that is expected: `all-MiniLM-L6-v2` is
trained on general web text and 10-Ks are dense financial and legal prose. That
gap is a real finding about the model/corpus pairing, not a bug to hide.

Two metrics are reported for recall because the word means two different things
once relevance is a set:

* **Recall@k (hit rate)** — did *at least one* correct chunk reach the top k.
  This is what a user experiences: they are served the moment one right answer
  surfaces, not when all fifteen restatements do.
* **CoverageRecall@k** — what *fraction* of the relevant set reached the top k.
  Bounded above by k/|G|, so it is pessimistic by construction here (mean |G| is
  5.0). Reported so the two are never confused.

### The ablation behind the default

| Metric | dense | MMR (λ=0.6) | hybrid (BM25+RRF) | hybrid+MMR |
|---|---|---|---|---|
| Recall@5 | 0.611 [0.39–0.83] | **0.778** [0.56–0.94] | 0.667 [0.44–0.83] | 0.500 [0.28–0.72] |
| MRR@10 | 0.542 [0.31–0.74] | **0.582** [0.36–0.77] | 0.475 [0.28–0.67] | 0.433 [0.23–0.64] |
| nDCG@10 | **0.433** [0.26–0.59] | 0.256 [0.16–0.34] | 0.393 [0.23–0.56] | 0.203 [0.11–0.33] |
| Precision@5 | **0.322** [0.17–0.48] | 0.156 [0.11–0.19] | 0.300 [0.17–0.43] | 0.100 [0.06–0.14] |

Brackets are bootstrapped 95% confidence intervals over n=18 answerable questions.

**This result is mixed, and it did not used to be.** An earlier version of this
README reported MMR losing on all four metrics. That table was measured against
an index built by a chunker with a real bug: when the tokenizer forced a window
to shrink, the next window still started at the original fixed stride, so the
words in between reached no chunk at all. Fixing it recovered 575 chunks
(5,205 → 5,780) and changed the ablation's sign on two of the four metrics.
The old numbers are gone rather than caveated.

What the current measurement says: MMR finds *a* relevant chunk more often
inside the top 5 (Recall@5 +0.167), and pays for it by roughly halving how many
of the retrieved chunks are relevant (Precision@5 −0.167, nDCG@10 −0.178).

The default stays **`use_mmr: false`**, because the top 5 chunks are what the
generator actually reads: a context window where half the excerpts are relevant
beats one where a sixth are, even if the latter finds a first hit slightly more
often. That is a judgement, not a measurement, and the confidence intervals
here are wide enough that neither choice is statistically established — which
is exactly why MMR stays behind `retrieval.use_mmr` with the ablation wired
into `eval --compare`.

The mechanism is worth stating: 10-Ks restate the same fact in MD&A (Item 7)
and again in the financial-statement notes (Item 8), and 20%-overlap windows
make adjacent chunks share text by construction. So the *relevant set itself is
full of near-duplicates* — and MMR's entire job is to suppress near-duplicates.
It is penalising exactly the chunks the gold set marks correct, which is also
why a gold set that rewarded answer *diversity* ("compare supply chain risk
across all five companies") would likely favour MMR.

### Hybrid retrieval: measured, and left off

BM25 was added on a specific hypothesis. Dense embeddings are good at paraphrase
and bad at exactness, and a 10-K question is often about a literal string — a
ticker, `Item 1A`, "goodwill impairment", a line item appearing verbatim in one
table and nowhere else. Cosine similarity has no notion of "this exact token must
appear", so the expectation was a recall win.

**The recall win showed up. The ranking cost showed up with it.** Against dense,
hybrid gains +0.056 Recall@5 and loses 0.067 MRR@10, 0.040 nDCG@10 and 0.022
Precision@5. It surfaces more relevant chunks somewhere in the top 5 while
ordering them worse.

The mechanism is reciprocal rank fusion doing exactly what it is designed to do.
RRF is deliberately score-blind — it fuses on position, which is what lets it
combine cosine similarity with BM25 despite the two living on unbounded and
incomparable scales. The cost of that blindness is that a confident,
well-calibrated dense ranking gets averaged against a noisier lexical one, and
the top of the list is where that averaging hurts most.

`hybrid+MMR` is the worst configuration on all four metrics, which is consistent
rather than surprising: fusion already flattened the ordering, and MMR then
suppresses near-duplicates out of a relevant set that is itself full of
near-duplicates.

**The default stays dense.** Not because hybrid was a bad idea, but because the
measurement does not support switching: the confidence intervals overlap almost
entirely at n=18, so none of these differences is statistically established. It
stays available behind `retrieval.use_hybrid` and wired into `eval --compare`,
because the case it was built for is real and a larger gold set — particularly
one weighted toward exact-term questions — is the experiment that would settle
it. Reporting it as a win on these numbers would be fitting noise.

### Refusal behaviour

The gold set includes 4 questions with no answer in the corpus (Tesla's
margins; an executive's exact salary, which lives in the proxy statement, not
the 10-K; patent filing counts; a customer satisfaction score). Measured top-1
cosine scores, printed by `insight-rag eval` and recorded per question under
`score_probe` / `score_range` in `evals/results/latest.json`:

| Question set | top-1 cosine range |
|---|---|
| 18 answerable questions | **0.520 – 0.745** |
| 4 unanswerable questions | **0.448 – 0.568** |

The distributions **overlap**, and that is the finding. To reject all four
unanswerable questions a `min_score` threshold must exceed 0.568 — which also
rejects 3 of the 18 genuine questions (0.520, 0.554, 0.562). There is no cutoff
that separates them cleanly on this set.

This is why `retrieval.min_score` defaults to `None`, and why refusal is
delegated to the generation step's `sufficient_context` flag, which reads the
retrieved *text* rather than thresholding a scalar. It is also why a similarity
score should never be shown to a user as a confidence value.

### Test suite

```
$ pytest
137 passed, 1 warning in 16.66s

$ ruff check src tests scripts
All checks passed!
```

---

## Architecture

Seven stages, each depending only on the one below it and on `types.py` /
`errors.py`. Every boundary is a frozen dataclass or a `Protocol`, which is what
makes the fake-embedder path and the stubbed-client tests possible.

```
scripts/fetch_corpus.py ──> data/raw/*.html          (gitignored, 73.5 MB)
                                  │
  ingestion/edgar.py ── rate-limited EDGAR client, CIK discovery
  ingestion/extract.py ─ HTML -> text -> `Item N` sections
                                  │  Document, Section
  chunking/sec_chunker.py ─ structural split, then 256-token windows
                                  │  Chunk
  embedding/  ── Embedder Protocol: sentence-transformer | fake
                                  │  EmbeddedChunk
  indexing/numpy_store.py ─ brute-force cosine + npy/jsonl persistence
                                  │
  retrieval/retriever.py ─ dense (+ optional MMR)
                                  │  RetrievedChunk
  generation/prompt.py ─── XML excerpts + JSON-schema contract
  generation/answerer.py ─ claude-opus-5, structured output
  generation/verify.py ─── 3-layer hallucination guard
                                  │  Answer, Citation, Groundedness
  cli.py · api/app.py
```

`cli.py` contains argument parsing and error→exit-code mapping only — zero
business logic — so every layer is unit-testable without spawning a subprocess.

### Design decisions worth defending

**Chunk size is 256 tokens, and that is not a free parameter.** It is the
verified `max_seq_length` of `all-MiniLM-L6-v2`. Chunking at 512 — the common
default — means the encoder silently truncates every chunk at 256 and the back
half becomes unretrievable, with no error anywhere. The chunker enforces the
limit against the model's *own tokenizer*, and the build log confirms it:
`max_tokens=256` across all 5,780 chunks.

The subtlety is what happens when the tokenizer disagrees with the word-count
window and forces one to shrink — routine on number-dense table text, where
`$1,234,567` is many wordpieces. The next window must resume from the *shrunk*
end, not from the stride the original window assumed; otherwise the words in
between are emitted in no chunk at all, and they are missing from the index
with no error anywhere. This project shipped that bug and it cost ~11% of the
corpus. `TestChunkSection::test_no_words_are_dropped_when_windows_shrink` pins
it with a tokenizer that returns 2 tokens per word.

**Structural splitting before token windowing.** Windows never cross an `Item`
boundary, because risk-factor language and revenue-recognition language should
never share a chunk. The `Item` label is also the natural citation unit, so it
rides on every chunk and is prepended to the embedded text as a breadcrumb.

**The table-of-contents trap.** Every 10-K opens with a contents page listing
each `Item`, so a naive regex finds each label about twice and every section
boundary lands in the TOC. Taking the *last* occurrence of each label fixes it.
This is covered by `TestSectionSplitting`, which asserts no section resolves
before the document body.

**numpy brute force, not FAISS or Chroma.** At 5,780 chunks × 384 dims (8.9 MB)
the cosine scan itself — matrix multiply plus top-k — has a p50 of **0.035 ms**,
and 1.02 ms even at a synthetic N=50,000 (`python scripts/bench_store.py`). The
~10 ms p50 above is almost entirely the MiniLM query encode (3.97 ms measured
on its own, plus per-call overhead), which an ANN index would not remove. The
index is not the bottleneck and is nowhere near being one. An ANN index
would add a dependency, an approximation error, and a crash mode to solve a
problem that does not exist here. Concretely: `faiss-cpu` reproducibly
segfaults inside `search()` on macOS arm64 once torch has run in the same
process (an OpenMP conflict; `faiss.omp_set_num_threads(1)` works around it,
`KMP_DUPLICATE_LIB_OK` does not). A portfolio project that segfaults on the
reviewer's laptop is worse than no project. Brute force is O(N·d) and stops
being reasonable somewhere around 10⁶ chunks; `numpy_store.py` warns above
200k and documents the swap path.

**Stable compound chunk ids (`AAPL-2024::0031`), not `[1] [2]` markers.** A
sequence number changes on every query, so a citation can't be compared across
requests or stored in a feedback table — and a single digit is trivially easy
for a model to emit without having used the chunk, whereas a distinctive id is
mostly copied only when actually attended to.

---

## The hallucination guard

The model returns a JSON object (via structured outputs) containing
`{sufficient_context, answer, citations[]}`, where each citation is
`{chunk_id, claim, quote}`. The **verbatim quote** is the load-bearing design
choice: it turns citation checking from a vibe into a mechanical test.

`generation/verify.py` is a pure function running three layers:

1. **Referential integrity** (deterministic) — does every cited `chunk_id`
   exist in the retrieved set? Catches fabricated sources outright.
2. **Quote provenance** (near-deterministic) — after NFKC normalisation, smart
   quotes → ASCII, whitespace collapse and casefolding, does the quote appear
   in the chunk? Exact substring scores 1.0; otherwise a sliding-window
   `difflib` ratio must clear 0.90. Normalisation matters: models routinely
   reflow whitespace when copying, and a naive `quote in chunk.text` has a
   false-positive rate high enough to make the signal useless.
3. **Answer coverage** (heuristic) — sentences with no matching citation claim.
   Deliberately weak, **reported and never enforced**.

Verification runs against `sanitize(chunk.text)` — the exact bytes the model
saw — not the raw chunk. Checking against the raw text would produce a false
`unsupported_quote` for any chunk containing a literal `</excerpt>`.

A server-side override also forces `sufficient_context` to `false` when an
answer cites nothing: an uncited "complete" answer is ungrounded by definition,
whatever the model claims about itself.

### What this guard cannot catch

Stated plainly, because a groundedness score presented without its blind spots
is worse than none:

* **Correct quote, overreaching claim.** The model quotes "leave accrues at
  1.25 days/month" accurately and concludes "so you get 20 days a year" —
  arithmetic the source never performed. Substring matching verifies
  *provenance*, never *entailment*. This is the largest gap.
* **Quote-stuffing.** A long, safely-copied quote attached to an unrelated
  claim passes layer 2; only the weak layer-3 heuristic pushes back.
* **Omission and cherry-picking.** Every sentence supported, the answer
  misleading because a contradicting excerpt was ignored.
* **Retrieval failure.** If the retrieved chunks are wrong, a perfectly
  grounded answer is confidently wrong. **Groundedness measures faithfulness
  to the sources, never correctness of the sources.**
* **Derived numbers.** Any figure computed rather than copied has no quote to
  match against.

Closing the entailment gap needs an NLI cross-encoder or an LLM judge. Both are
documented as the next step rather than shipped, because each doubles either
startup RAM or per-query cost. The `0.90` and `0.5` thresholds are tuned by
inspection, not by data — that is the weakest part of this design, and the fix
(hand-label ~50 pairs, sweep both, publish the PR curve) is listed below.

---

## How the gold set was built, and its limits

**This is the part to read most sceptically**, because a self-graded eval is
easy to make flattering.

`evals/gold_set.json` is 22 questions, written by hand by reading actual chunks
pulled from the built index. **No LLM generated the questions or the labels**,
so the file is reproducible with no API key. `scripts/build_gold_set.py` holds
the authored specs and regenerates it.

Three things were done deliberately:

1. **Relevance is a set, not a single id.** This is not a nicety. Apple's
   FY2022 net sales figure `394,328` appears in **19 chunks across three
   filings**, because 10-Ks restate figures in comparatives and notes. A gold
   set naming one and marking the other eighteen wrong measures luck. Mean
   relevant chunks per answerable question: **5.0**.
2. **Questions are paraphrased, not extractive.** They deliberately avoid the
   source chunk's distinctive nouns and numbers ("Which supplier arrangement
   does Apple flag as a hazard when a part is made by exactly one vendor?" for a
   chunk saying "custom components available from only one source"). A
   generator that echoes chunk wording produces an eval measuring string
   overlap rather than semantic retrieval.
3. **18% of questions are unanswerable**, to measure refusal — otherwise a
   system that always answers scores identically to one that knows when to stop.

The relevant sets are enumerated mechanically by a recorded regex within a
recorded scope (ticker/year/item), and the builder **fails loudly** if a set
falls outside hand-set bounds. Be precise about what that check does: it is a
**cardinality** check. It catches an empty set from a typo'd regex and a
runaway set from a too-loose one — four patterns were rewritten because of it —
but it cannot see that an individual member fails to answer the question.

It did not, for example, catch q13: its pattern had a bare `multicultural` arm
that matched P&G's "aspiration to achieve 40% multicultural representation"
chunks, which state a goal rather than a reported composition, and the question
was unscoped by year across four filings whose figures disagree (41%/30%,
42%/32%, 42%/33%). That was found by reading the labelled chunks, not by the
builder. q13 is now scoped to FY2024 and its pattern requires the
reported-composition sentence. Assume there are others; the honest control here
is reading the labels, and the bounds check only makes that cheaper.

**Limitations, stated plainly:**

* **22 questions is small.** The confidence intervals show it. This is enough
  to catch a regression, not enough to make fine-grained claims.
* **Author bias.** I wrote both the retriever and the questions. I avoided
  copying chunk wording, but I cannot fully rule out having written questions
  this pipeline happens to suit. An independent question set would be stronger.
* **Regex-defined relevance can be wrong.** It is a proxy for "this chunk
  answers the question". The bounds check constrains the *size* of a relevant
  set; it does not make its members correct — see q13 above.
* **Labels are positional chunk ids**, so they are only valid against the index
  build they were made from. The gold set records that index's fingerprint and
  `insight-rag eval` refuses to score against a different one, because the
  failure mode otherwise is a plausible-looking table of silently wrong,
  much lower numbers. After any corpus refresh or chunking change, re-run
  `python scripts/build_gold_set.py`.
* **Item 15 (exhibit indexes) is excluded** from indexing as near-duplicate
  boilerplate, so nothing tests retrieval over it.
* **Financial tables flatten badly** into text (`3 ) % $ 394, 328`), which
  degrades numeric Q&A. Table-aware parsing is not implemented, and I would not
  claim numeric lookup works well.

---

## Setup

Requires **Python 3.11–3.13** — torch has no reliable 3.14 wheels yet.

```bash
git clone <repo> && cd insight-rag
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # ends with `-e .`; 899 MB venv, dominated by torch (508 MB)
pip install -e .                       # explicit if you installed deps another way

export INSIGHT_RAG_CORPUS__USER_AGENT="your-name your@email.com"
python scripts/fetch_corpus.py
insight-rag ingest
insight-rag doctor
```

**The install must be editable, and it must be from the source checkout.**
`insight-rag` is a console script declared in `pyproject.toml`, so without
installing the package there is no command to run; and `config.REPO_ROOT` is
resolved relative to the package source, so a non-editable `pip install .`
would look for `configs/default.yaml`, `data/raw/` and `evals/` inside
site-packages and silently find none of them.

SEC requires a descriptive `User-Agent` with a contact address on every request
— it returns **403** without one and **200** with one. The client stays at
5 req/sec against SEC's documented 10/sec ceiling. The shipped default carries
an `example.com` address, and `fetch_corpus.py` refuses to run with it rather
than sending live SEC requests from an undeliverable contact.

No API key is needed for any of the above.

### Commands

| Command | Needs a key? | What it does |
|---|---|---|
| `insight-rag doctor` | no | Environment, deps, corpus, index, credential status |
| `insight-rag ingest` | no | Build the index (33 s warm, ~50 s including the first model download) |
| `insight-rag stats` | no | Index manifest, chunks per company and Item |
| `insight-rag search "..."` | **no** | Retrieval only — the demo that always works |
| `insight-rag eval --compare` | no | Full metrics + the dense/MMR ablation. `--json` prints the payload, `--no-write` skips writing `evals/results/latest.json` |
| `insight-rag ask "..."` | **yes** | Full RAG with verified citations |
| `insight-rag serve` | no to boot | FastAPI service |
| `python scripts/bench_store.py` | no | Vector-store benchmark (numpy, and faiss if importable) |
| `python scripts/check_reproducible.py` | no | Rebuild + hash the vectors, run the eval 3x, diff |
| `ruff check src tests scripts` | no | Lint (config in `pyproject.toml`) |

`insight-rag eval` writes one reference artifact, `evals/results/latest.json`,
overwriting it in place, so repeated runs do not pile up near-identical files.

Exit codes: `0` ok · `2` config · `3` missing credential · `4` index missing or
stale · `5` corpus empty.

---

## The no-API-key contract

This is enforced structurally, not promised. The `anthropic` import is deferred
into the functions that need it, so the entire retrieval and evaluation path
imports and runs even if the SDK is absent.

Verified, with `ANTHROPIC_API_KEY` unset:

```
$ insight-rag search "How does Apple describe single-source suppliers?" -k 3
[1] score=0.6183  AAPL FY2023, Item 1  (AAPL-2023::0006)
[2] score=0.6147  AAPL FY2025, Item 1  (AAPL-2025::0007)
[3] score=0.5996  AAPL FY2022, Item 1  (AAPL-2022::0006)
...                                                          exit 0

$ insight-rag ask "What were net sales?"
error: ANTHROPIC_API_KEY is not set, so answer generation is unavailable.
hint:  export ANTHROPIC_API_KEY=sk-ant-...   Retrieval and evaluation work
       without it - try `insight-rag search "..."` or `insight-rag eval`.
                                                             exit 3
```

---

## HTTP API

```bash
insight-rag serve --port 8000
```

| Endpoint | Key? | Purpose |
|---|---|---|
| `GET /health` | no | Liveness. Never touches the index. |
| `GET /ready` | no | Readiness — 503 during model warm-up |
| `POST /search` | **no** | Retrieval only |
| `POST /query` | yes | Full RAG; **503 `generation_unavailable`** without a key |
| `GET /chunks/{id}` | no | Expand a citation into its full source text |

`/health` and `/ready` are split because they answer different questions —
liveness (should the orchestrator restart me?) vs readiness (should the load
balancer route to me?). With a multi-second model load at boot, collapsing them
means either failing health checks during warm-up or routing traffic to a
server whose index isn't loaded.

Verified live (server booted, curled, shut down cleanly):

```console
$ curl -s localhost:8000/health
{"status":"ok","version":"0.1.0","model":"claude-opus-5","index_loaded":true,
 "chunk_count":5780,"embedding_model":"sentence-transformers/all-MiniLM-L6-v2",
 "generation_enabled":false}

$ curl -s -XPOST localhost:8000/search -H 'Content-Type: application/json' \
    -d '{"query":"How does Walmart define comparable store sales?","top_k":2}'
took_ms: 79.93                                    # first request, model warm-up
  [1] 0.6783 WMT FY2026, Item 1A (WMT-2026::0030)
  [2] 0.6745 WMT FY2025, Item 7  (WMT-2025::0023)

$ curl -s -XPOST localhost:8000/query -d '{"query":"..."}'      # HTTP 503
{"error":{"code":"generation_unavailable","message":"ANTHROPIC_API_KEY is not
 configured on the server. POST /search for retrieval-only results, which needs
 no credential."}}

$ curl -s localhost:8000/chunks/NOPE-9999::0000                 # HTTP 404
{"error":{"code":"chunk_not_found","message":"no chunk with id 'NOPE-9999::0000'"}}
```

Every error shares one envelope, including 422 — FastAPI's default
`{"detail": [...]}` handler is overridden so clients parse one shape.

"I don't know" and "this answer failed groundedness" are both **200s**. They are
correct, successfully-computed responses; returning 5xx for them would make
every client treat the safest behaviour as an outage.

The index and encoder load once in the `lifespan` context manager and live on
`app.state`, reached through `Depends()` providers so tests override them with
fakes. Note this loads **per worker process** — run a single worker, or the
encoder and index are duplicated in RAM per worker.

---

## Generation details

Model is `claude-opus-5` with adaptive thinking and structured outputs:

```python
{
    "model": "claude-opus-5",
    "thinking": {"type": "adaptive"},
    "output_config": {"effort": "low",
                      "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
}
```

`temperature`, `top_p`, `top_k` and `budget_tokens` are **never** sent — they
are removed on this model and return 400. A unit test asserts their absence so
a future edit can't reintroduce them.

`response.stop_reason` is checked **before** reading `response.content`: a
refusal returns HTTP 200 with empty content, so indexing `content[0]`
unconditionally is a real bug. `max_tokens` truncation is also caught, since
schema conformance isn't guaranteed on a truncated response.

Cost is tracked per answer from `usage` at the documented $5/$25 per MTok.

**Not verified live: no `ANTHROPIC_API_KEY` was available in the environment
where this was built.** The generation path is exercised end-to-end by unit
tests with a stubbed client — covering the request contract, refusal handling,
truncation, malformed JSON, citation enrichment, the guard, and the forced
`sufficient_context` override — but no real API call has been made. Treat the
generation layer as tested-but-not-live-verified; retrieval and evaluation are
both.

---

## Project layout

```
insight-rag/
├── README.md · LICENSE · requirements.txt · pyproject.toml · Makefile
├── .env.example · .gitignore
├── configs/default.yaml            # non-secret tunables
├── data/raw/                       # gitignored; fetched by script
├── evals/
│   ├── gold_set.json               # 22 hand-written questions, committed
│   └── results/latest.json         # the one reference run, committed
├── scripts/
│   ├── fetch_corpus.py             # live EDGAR download
│   ├── build_gold_set.py           # regenerates the gold set + sanity checks
│   ├── bench_store.py              # numpy (and faiss, if present) search benchmark
│   └── check_reproducible.py       # rebuild hash + repeated-eval check
├── src/insight_rag/
│   ├── config.py types.py errors.py cli.py
│   ├── ingestion/  edgar.py extract.py
│   ├── chunking/   sec_chunker.py
│   ├── embedding/  base.py sentence_transformer.py fake.py
│   ├── indexing/   numpy_store.py pipeline.py
│   ├── retrieval/  retriever.py
│   ├── generation/ prompt.py answerer.py verify.py
│   ├── evaluation/ metrics.py runner.py
│   └── api/        app.py models.py
└── tests/          conftest.py unit/{chunking,retrieval,generation,config_and_api}
```

Configuration precedence is **defaults < `configs/default.yaml` < environment <
CLI flags**. Secrets are environment-only: `anthropic_api_key` in a YAML file
raises a `ConfigError` rather than being quietly honoured, and there is no CLI
flag for it (that would leak into shell history).

---

## Data quirks handled

Two came out of running this against real EDGAR data, and both are the kind of
thing that silently corrupts a corpus:

* **J&J uses a 52/53-week fiscal year.** Its FY2022 10-K has a period-end date
  of `2023-01-01`, so a naive `report_date[:4]` labels it FY2023 and it
  overwrites the real FY2023 filing on disk — same `doc_id`, one filing lost.
  Periods ending in the first days of January are attributed to the prior year;
  Walmart's Jan 31 year-end is late enough to keep its own year, matching how
  Walmart labels it. A duplicate-`doc_id` guard logs and skips rather than
  overwriting.
* **`XOM` maps to a CIK with no 10-K filings** in `company_tickers.json`. The
  client logs a clear warning instead of failing silently; the default ticker
  list uses `PG` instead.

Corpus actually retrieved: **19 filings** — Walmart has only 3 10-Ks in EDGAR's
"recent" submissions block, so it contributes 3 rather than 4.

* **The corpus is a rolling window, not a pinned snapshot.**
  `scripts/fetch_corpus.py` takes the newest `years` 10-Ks from EDGAR's live
  submissions feed, so a fresh clone run next year gets a different set: the
  oldest fiscal year rolls out, chunk ordinals shift, and every label naming a
  dropped filing becomes unmatchable. That is why the gold set records the
  index fingerprint it was built against (`7c80f7b18ed706d8`) and why
  `insight-rag eval` **fails** rather than quietly reporting lower numbers when
  they disagree. Regenerate with `python scripts/build_gold_set.py` after any
  corpus refresh. Pinning exact accessions in a committed lock file would be
  strictly better and is not implemented.

---

## What I'd do next

Ordered by value per unit of work:

1. **Swap in `BAAI/bge-small-en-v1.5`.** Also 384-dim, so the index code and
   chunk schema are untouched, but it doubles usable chunk length to 512
   tokens. The cleanest available quality win, and a genuine A/B since the
   eval harness already exists.
2. **Hybrid BM25 + reciprocal-rank fusion.** Financial queries are full of
   exact tokens (ticker symbols, line-item names, figures) that a dense
   encoder blurs. RRF avoids the score-scale mismatch that makes naive fusion
   worse than either retriever alone.
3. **Calibrate the guard's thresholds.** Hand-label ~50 (quote, chunk) pairs,
   sweep the 0.90 and 0.5 cutoffs, publish the precision/recall curve. This
   replaces the weakest part of the current design with data.
4. **NLI entailment as layer 4** to close the correct-quote/overreaching-claim
   gap — the guard's largest blind spot.
5. **Grow and diversify the gold set** past 100 questions, ideally with
   questions written by someone who did not write the retriever, plus
   cross-company and cross-year comparative questions (which is where RAG
   earns its place over keyword search, and which this set barely covers).
6. **LLM-as-judge for answer quality**, with a different model family as judge
   than as generator, and Cohen's κ against ~50 human labels reported
   alongside. Without that κ the judge scores are decorative.
7. **Table-aware extraction**, so numeric Q&A stops depending on flattened
   table text.

---

## License

MIT — see [LICENSE](LICENSE).

Filings are public-domain US government documents retrieved from SEC EDGAR.
They are not redistributed here; `scripts/fetch_corpus.py` downloads them.
