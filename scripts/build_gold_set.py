#!/usr/bin/env python3
"""Build evals/gold_set.json from hand-authored question specs.

HOW THIS GOLD SET WAS MADE (see README - this matters for interpreting scores)

Every question below was written by a human reading actual chunks pulled from
the built index. No LLM generated them, and no API key is needed to reproduce
this file. For each question the author:

  1. read a real chunk and wrote a question that chunk answers,
  2. wrote it in *paraphrase*, deliberately avoiding the source chunk's
     distinctive nouns and numbers where possible, and
  3. defined relevance as a SET, not a single id.

(3) is not a nicety. 10-Ks restate the same fact in MD&A (Item 7) and again in
the financial-statement notes (Item 8), and 20%-overlap windows make adjacent
chunks share text by construction. Apple's FY2022 total net sales figure
"394,328" appears in 15 chunks across three filings. A gold set that names one
of them and calls the other fourteen wrong is measuring luck, not retrieval.

So relevance here is: any chunk that, on its own, actually answers the
question. The `match` regex plus the scope filters below enumerate that set
mechanically from the real index; `expect_min`/`expect_max` are the author's
sanity bounds, and the script fails loudly if the count falls outside them -
that is what stops a typo'd regex from silently producing an empty or
runaway relevant set.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insight_rag.config import load_config  # noqa: E402
from insight_rag.indexing.numpy_store import NumpyVectorStore  # noqa: E402

# ticker/year/item scope each question so the relevant set is well defined.
# `match` is matched against chunk text, case-insensitively.
SPECS: list[dict] = [
    # ---------------- answerable ----------------
    dict(
        id="q01",
        question="Which supplier arrangement does Apple flag as a hazard when a "
        "part is made by exactly one vendor?",
        ticker="AAPL",
        items=["1", "1A"],
        match=r"only one source",
        answer="Apple warns that its new products often use custom components "
        "available from only one source, leaving it exposed to supply "
        "shortages and price increases.",
        expect=(3, 10),
    ),
    dict(
        id="q02",
        question="What did Apple report as its worldwide sales total for fiscal 2022?",
        ticker="AAPL",
        years=[2022],
        match=r"394,328",
        answer="Total net sales of $394,328 million for fiscal 2022.",
        expect=(1, 6),
    ),
    dict(
        id="q03",
        question="Roughly how large was Johnson & Johnson's global headcount in its "
        "2023 annual report?",
        ticker="JNJ",
        years=[2023],
        match=r"131,900",
        answer="Approximately 131,900 employees worldwide.",
        expect=(1, 8),
    ),
    dict(
        id="q04",
        question="Describe the intrusion Microsoft disclosed in which an attacker "
        "guessed credentials on a disused account.",
        ticker="MSFT",
        match=r"password spray",
        answer="A nation-state associated threat actor used a password spray attack "
        "beginning in late November 2023 to compromise a legacy test account, "
        "then reached Microsoft email accounts and some source code repositories.",
        expect=(2, 8),
    ),
    dict(
        id="q05",
        question="What earnings-per-share and cash-conversion targets does Procter & "
        "Gamble set out in its stated long-term growth plan?",
        ticker="PG",
        match=r"growth algorithm",
        answer="Core EPS growth of mid-to-high single digits and adjusted free cash "
        "flow productivity of 90% or greater, alongside organic sales growth "
        "above market rates.",
        expect=(2, 12),
    ),
    dict(
        id="q06",
        question="When Walmart remodels a location, what size change causes it to be "
        "left out of the same-store sales figure?",
        ticker="WMT",
        match=r"more than five percent",
        answer="A relocation or expansion that changes the store's retail square feet "
        "by more than five percent excludes it from comparable sales.",
        expect=(1, 8),
    ),
    dict(
        id="q07",
        question="Why does Walmart say a ratings agency lowering its grade would hurt it?",
        ticker="WMT",
        match=r"downgrade",
        answer="A downgrade could raise future borrowing costs, impair access to "
        "capital and credit markets, and reduce its flexibility in the "
        "commercial paper market.",
        expect=(2, 15),
    ),
    dict(
        id="q08",
        question="What share of the laundry and fabric market does Procter & Gamble "
        "claim to hold?",
        ticker="PG",
        match=r"over 35%|35% market share",
        answer="P&G says it is the global market leader in fabric care with over 35% "
        "market share, primarily behind Tide, Ariel and Downy.",
        expect=(1, 8),
    ),
    dict(
        id="q09",
        question="What guiding document does Johnson & Johnson say sets out its "
        "obligations to patients and shareholders?",
        ticker="JNJ",
        match=r"Credo[^.]{0,120}responsibilit",
        answer="Our Credo, which states the company's responsibilities to patients, "
        "consumers, customers, healthcare professionals, employees, communities "
        "and shareholders.",
        expect=(1, 12),
    ),
    dict(
        id="q10",
        question="What does Microsoft say about employees organising collectively?",
        ticker="MSFT",
        match=r"unioniz",
        answer="Microsoft's workforce is predominantly non-unionized, but more U.S. "
        "workers are exercising the right to form or join a union, which could "
        "raise costs and force operational changes.",
        expect=(2, 15),
    ),
    dict(
        id="q11",
        question="Where does Apple say most of its hardware is physically assembled?",
        ticker="AAPL",
        match=r"outsourcing partners[^.]{0,60}primarily in Asia",
        answer="Substantially all hardware is manufactured by outsourcing partners "
        "located primarily in Asia, with some Mac computers made in the U.S. "
        "and Ireland.",
        expect=(1, 10),
    ),
    dict(
        id="q12",
        question="What does Johnson & Johnson say about the odds that a research "
        "programme becomes a sellable product?",
        ticker="JNJ",
        match=r"commercially viable products",
        answer="Only a very few biopharmaceutical research and development programs "
        "result in commercially viable products.",
        expect=(1, 10),
    ),
    dict(
        # Scoped to one fiscal year on purpose. The composition figures move
        # year to year (FY2023 41%/30%, FY2024-25 42%/32%, FY2026 42%/33%), so
        # an unscoped question asserts a single reference answer against four
        # mutually contradicting filings. The pattern also has to require the
        # reported-composition sentence: a bare `multicultural` arm matched the
        # "aspiration to achieve 40% multicultural representation" chunks,
        # which state a goal and answer nothing.
        id="q13",
        question="What gender and background composition did Procter & Gamble report "
        "for its staff in its fiscal 2024 annual report?",
        ticker="PG",
        years=[2024],
        match=r"\d+% of our global employees are women",
        answer="42% of global employees are women and 32% of U.S. employees identify "
        "as multicultural.",
        expect=(1, 4),
    ),
    dict(
        id="q14",
        question="What penalties does Apple say could follow from breaking its own "
        "stated commitments about handling customer information?",
        ticker="AAPL",
        match=r"privacy polic[^.]{0,200}(penalt|proceeding)|failure[^.]{0,120}privacy",
        answer="Failure to comply with its privacy statements or with privacy and data "
        "protection laws could bring inquiries, proceedings and penalties from "
        "governmental entities, plus significant costs and forced changes to "
        "business practices.",
        expect=(3, 30),
    ),
    dict(
        id="q15",
        question="Which corporate transaction does Johnson & Johnson tie to its 2023 "
        "operating cash flow discussion?",
        ticker="JNJ",
        years=[2023],
        match=r"gain on the Kenvue separation",
        answer="The Kenvue separation, whose gain is reconciled out of net earnings in "
        "the 2023 cash flow from operations discussion.",
        expect=(1, 15),
    ),
    dict(
        id="q16",
        question="How does Microsoft characterise how hard it is for a new rival to "
        "enter its markets?",
        ticker="MSFT",
        match=r"[Bb]arriers to entry",
        answer="Barriers to entry in many of its businesses are low, and those areas "
        "evolve rapidly with disruptive technologies and frequent new product "
        "introductions.",
        expect=(1, 10),
    ),
    dict(
        id="q17",
        question="What deceptive technique does Apple describe attackers using to trick "
        "staff into handing over login details?",
        ticker="AAPL",
        match=r"fraudulently induce",
        answer="Third parties can fraudulently induce Apple's or its vendors' employees "
        "or customers into disclosing user names, passwords or other sensitive "
        "information.",
        expect=(1, 10),
    ),
    dict(
        id="q18",
        question="Which cost pressures does Procter & Gamble say it manages through "
        "pricing and sourcing decisions?",
        ticker="PG",
        match=r"pricing actions, cost saving projects and sourcing decisions",
        answer="Commodity and input cost fluctuations - including transport, energy, "
        "pension and healthcare - which it manages via pricing actions, cost "
        "saving projects and sourcing decisions.",
        expect=(3, 30),
    ),
    # ---------------- deliberately unanswerable ----------------
    # ~18% of the set. These measure refusal behaviour, which is otherwise
    # completely untested: a system that always answers scores identically to
    # one that knows when to stop.
    dict(
        id="u01",
        question="What was Tesla's automotive gross margin in fiscal 2024?",
        answerable=False,
        answer="Tesla is not in this corpus, which covers only Apple, Microsoft, "
        "Johnson & Johnson, Walmart and Procter & Gamble.",
    ),
    dict(
        id="u02",
        question="What is the exact base salary paid to Apple's chief executive?",
        answerable=False,
        answer="Executive compensation detail lives in the proxy statement (DEF 14A); "
        "Item 11 of the 10-K incorporates it by reference rather than stating it.",
    ),
    dict(
        id="u03",
        question="How many patent applications did Microsoft file during the year?",
        answerable=False,
        answer="10-K filings do not disclose annual patent application counts.",
    ),
    dict(
        id="u04",
        question="What customer satisfaction score did Walmart record for its stores?",
        answerable=False,
        answer="Walmart does not report a customer satisfaction score in its 10-K.",
    ),
]


def main() -> int:
    cfg = load_config()
    store, manifest = NumpyVectorStore.load(cfg.index_dir)

    questions: list[dict] = []
    failures: list[str] = []

    for spec in SPECS:
        if not spec.get("answerable", True):
            questions.append(
                {
                    "id": spec["id"],
                    "question": spec["question"],
                    "answerable": False,
                    "relevant_chunk_ids": [],
                    "reference_answer": spec["answer"],
                }
            )
            continue

        rx = re.compile(spec["match"], re.IGNORECASE)
        relevant = []
        for c in store.chunks:
            if spec.get("ticker") and c.ticker != spec["ticker"]:
                continue
            if spec.get("years") and c.fiscal_year not in spec["years"]:
                continue
            if spec.get("items") and c.item not in spec["items"]:
                continue
            if rx.search(c.text):
                relevant.append(c.chunk_id)

        lo, hi = spec["expect"]
        if not (lo <= len(relevant) <= hi):
            failures.append(
                f"{spec['id']}: {len(relevant)} relevant chunks, expected {lo}-{hi} "
                f"(pattern {spec['match']!r})"
            )

        questions.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "answerable": True,
                "relevant_chunk_ids": sorted(relevant),
                "reference_answer": spec["answer"],
                "scope": {
                    k: spec[k] for k in ("ticker", "years", "items") if k in spec
                },
                "relevance_pattern": spec["match"],
            }
        )

    if failures:
        print("Relevant-set sanity checks FAILED:", file=sys.stderr)
        for f in failures:
            print("  " + f, file=sys.stderr)
        return 1

    answerable = [q for q in questions if q["answerable"]]
    payload = {
        "schema_version": 1,
        "built_against_index": {
            "corpus_fingerprint": manifest.corpus_fingerprint,
            "num_chunks": manifest.num_chunks,
            "num_docs": manifest.num_docs,
            "embedding_model": manifest.embedding_model,
        },
        "provenance": (
            "Hand-written by a human reading real chunks from the built index. "
            "No LLM was used to generate questions or labels. Relevance is a SET: "
            "every chunk that independently answers the question is labelled "
            "relevant, enumerated by the recorded regex within the recorded scope."
        ),
        "counts": {
            "total": len(questions),
            "answerable": len(answerable),
            "unanswerable": len(questions) - len(answerable),
            "mean_relevant_per_answerable": round(
                sum(len(q["relevant_chunk_ids"]) for q in answerable) / len(answerable), 2
            ),
        },
        "questions": questions,
    }

    out = Path(cfg.eval.gold_set)
    out = out if out.is_absolute() else Path(__file__).resolve().parents[1] / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Wrote {out}")
    print(
        f"  {payload['counts']['total']} questions "
        f"({payload['counts']['answerable']} answerable, "
        f"{payload['counts']['unanswerable']} unanswerable)"
    )
    print(f"  mean relevant chunks per answerable question: "
          f"{payload['counts']['mean_relevant_per_answerable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
