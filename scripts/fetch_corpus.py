#!/usr/bin/env python3
"""Download the SEC 10-K corpus into data/raw/ (gitignored).

Makes the project reproducible from a fresh clone: no filings are committed,
only this script. 19 filings, 73.5 MB of HTML, ~2 minutes at the default
5 req/sec (measured; see README).

EDGAR's submissions feed is a rolling window, so the exact set of filings
depends on when you run this. `evals/gold_set.json` records the corpus
fingerprint it was built against and `insight-rag eval` refuses to score
against a different one - regenerate it with scripts/build_gold_set.py after a
corpus refresh.

    python scripts/fetch_corpus.py                    # default 5 companies x 4 years
    python scripts/fetch_corpus.py --tickers AAPL,MSFT --years 2

Set a real contact address before running against SEC:
    export INSIGHT_RAG_CORPUS__USER_AGENT="your-name your@email.com"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insight_rag.config import load_config  # noqa: E402
from insight_rag.errors import ConfigError  # noqa: E402
from insight_rag.ingestion.edgar import PLACEHOLDER_DOMAINS, EdgarClient  # noqa: E402


def check_user_agent(user_agent: str) -> None:
    """Fail before the first request if the contact address is a placeholder.

    The shipped default (`... contact@example.com`) contains an '@', so it
    satisfies EdgarClient's own guard. Skipping the export step would otherwise
    send ~26 live requests to sec.gov carrying an undeliverable address.
    """
    if any(domain in user_agent.lower() for domain in PLACEHOLDER_DOMAINS):
        raise ConfigError(
            f"corpus.user_agent is still the placeholder {user_agent!r}. SEC's "
            "fair-access policy requires a real contact address. Set one:\n"
            '    export INSIGHT_RAG_CORPUS__USER_AGENT="your-name your@email.com"'
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", help="comma-separated, overrides config")
    parser.add_argument("--years", type=int, help="filings per company")
    parser.add_argument("--force", action="store_true", help="re-download existing filings")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )

    cfg = load_config()
    try:
        check_user_agent(cfg.corpus.user_agent)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code

    tickers = (
        tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip())
        if args.tickers
        else cfg.corpus.tickers
    )
    years = args.years or cfg.corpus.years

    out_dir = cfg.raw_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    downloaded = skipped = failed = 0

    with EdgarClient(cfg.corpus.user_agent, cfg.corpus.rate_limit_per_sec) as client:
        print(f"Resolving {len(tickers)} tickers to CIKs...", file=sys.stderr)
        cik_map = client.ticker_to_cik()

        for ticker in tickers:
            cik = cik_map.get(ticker)
            if not cik:
                print(f"  ! {ticker}: not found in company_tickers.json", file=sys.stderr)
                failed += 1
                continue

            try:
                refs = client.recent_filings(ticker, cik, form="10-K", limit=years)
            except Exception as exc:
                print(f"  ! {ticker}: submissions lookup failed: {exc}", file=sys.stderr)
                failed += 1
                continue

            for ref in refs:
                path = out_dir / f"{ref.doc_id}.html"
                meta_path = out_dir / f"{ref.doc_id}.json"

                if path.exists() and not args.force:
                    print(f"  = {ref.doc_id}: cached", file=sys.stderr)
                    skipped += 1
                    if meta_path.exists():
                        manifest.append(json.loads(meta_path.read_text()))
                    continue

                try:
                    html = client.fetch_document(ref)
                except Exception as exc:
                    print(f"  ! {ref.doc_id}: download failed: {exc}", file=sys.stderr)
                    failed += 1
                    continue

                path.write_text(html, encoding="utf-8")
                meta = {
                    "doc_id": ref.doc_id,
                    "ticker": ref.ticker,
                    "company": ref.company,
                    "cik": ref.cik,
                    "form": ref.form,
                    "fiscal_year": ref.fiscal_year,
                    "filing_date": ref.filing_date,
                    "report_date": ref.report_date,
                    "accession": ref.accession,
                    "source_url": ref.url,
                    "bytes": len(html),
                }
                meta_path.write_text(json.dumps(meta, indent=2))
                manifest.append(meta)
                downloaded += 1
                print(f"  + {ref.doc_id}: {len(html):,} bytes", file=sys.stderr)

    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))

    total_bytes = sum(int(m["bytes"]) for m in manifest)
    print(
        f"\nCorpus: {len(manifest)} filings "
        f"({downloaded} downloaded, {skipped} cached, {failed} failed), "
        f"{total_bytes / 1_000_000:.1f} MB -> {out_dir}",
        file=sys.stderr,
    )
    return 1 if not manifest else 0


if __name__ == "__main__":
    raise SystemExit(main())
