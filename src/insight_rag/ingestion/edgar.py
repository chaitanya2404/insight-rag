"""SEC EDGAR client.

Every request needs a descriptive User-Agent with a contact address - EDGAR
returns 403 without one. SEC documents a 10 req/sec ceiling; we stay at 5.

Discovery path:
    company_tickers.json           ticker -> CIK
    submissions/CIK##########.json CIK    -> recent filings
    Archives/edgar/data/<cik>/<accession-without-dashes>/<primaryDocument>
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

# IANA-reserved documentation domains. A contact address here is guaranteed
# undeliverable, so it is worse than no address at all.
PLACEHOLDER_DOMAINS = ("example.com", "example.org", "example.net", "example.edu")


@dataclass(frozen=True)
class FilingRef:
    """A filing located but not yet downloaded."""

    ticker: str
    company: str
    cik: str
    form: str
    filing_date: str
    report_date: str
    accession: str
    primary_document: str

    @property
    def fiscal_year(self) -> int:
        """Fiscal year from the period-of-report date, not the filing date.

        A 10-K filed 2024-11-01 covers FY2024; using the filing date would be
        right by luck for calendar-year filers and wrong for everyone else.

        52/53-week fiscal calendars need one correction. J&J's FY2022 ends
        2023-01-01, so a naive `report_date[:4]` labels it FY2023 and collides
        with the real FY2023 (ending 2023-12-31) - two different filings
        claiming the same doc_id. A period ending in the first days of January
        belongs to the prior year. Walmart's 2026-01-31 year-end is late enough
        in January to keep its own year, which matches how Walmart labels it.
        """
        year, month, day = (int(p) for p in self.report_date.split("-"))
        if month == 1 and day <= 14:
            return year - 1
        return year

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}-{self.fiscal_year}"

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=int(self.cik),
            accession=self.accession.replace("-", ""),
            document=self.primary_document,
        )


class EdgarClient:
    """Rate-limited EDGAR reader. Retries transient failures with backoff."""

    def __init__(self, user_agent: str, rate_limit_per_sec: float = 5.0, timeout: float = 30.0):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC requires a descriptive User-Agent containing a contact email; "
                f"got {user_agent!r}"
            )
        # The shipped default carries an example.com address. It satisfies the
        # '@' check, so without this a user who skips the export step sends
        # dozens of requests to sec.gov with an undeliverable contact - exactly
        # what SEC's fair-access policy asks you not to do.
        if any(domain in user_agent.lower() for domain in PLACEHOLDER_DOMAINS):
            raise ValueError(
                f"User-Agent {user_agent!r} uses a placeholder contact address. "
                "SEC needs a real one: "
                'export INSIGHT_RAG_CORPUS__USER_AGENT="your-name your@email.com"'
            )
        self._min_interval = 1.0 / rate_limit_per_sec
        self._last_request = 0.0
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            follow_redirects=True,
        )

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------ #

    def _get(self, url: str, attempts: int = 4) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(attempts):
            elapsed = time.monotonic() - self._last_request
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request = time.monotonic()
            try:
                resp = self._client.get(url)
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (429, 503) and attempt < attempts - 1:
                    backoff = 2.0 * (attempt + 1)
                    log.warning(
                        "edgar.retry url=%s status=%s sleep=%.1fs",
                        url,
                        resp.status_code,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
            except httpx.HTTPError as exc:  # network-level
                last = exc
                if attempt == attempts - 1:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after {attempts} attempts") from last

    # ------------------------------------------------------------------ #

    def ticker_to_cik(self) -> dict[str, str]:
        """Map uppercase ticker -> zero-padded 10-digit CIK."""
        data: dict[str, Any] = json.loads(self._get(TICKERS_URL).text)
        out: dict[str, str] = {}
        for entry in data.values():
            out[str(entry["ticker"]).upper()] = f"{int(entry['cik_str']):010d}"
        log.info("edgar.tickers count=%d", len(out))
        return out

    def recent_filings(
        self, ticker: str, cik: str, form: str = "10-K", limit: int = 4
    ) -> list[FilingRef]:
        """Most recent `limit` filings of `form` for one company, newest first."""
        data = json.loads(self._get(SUBMISSIONS_URL.format(cik=int(cik))).text)
        company = data.get("name", ticker)
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        refs: list[FilingRef] = []
        for i, f in enumerate(forms):
            if f != form:
                continue
            refs.append(
                FilingRef(
                    ticker=ticker.upper(),
                    company=company,
                    cik=cik,
                    form=f,
                    filing_date=recent["filingDate"][i],
                    report_date=recent["reportDate"][i],
                    accession=recent["accessionNumber"][i],
                    primary_document=recent["primaryDocument"][i],
                )
            )
            if len(refs) >= limit:
                break

        # Two filings resolving to the same doc_id would silently overwrite one
        # another on disk. Keep the newer one and say so.
        seen: dict[str, FilingRef] = {}
        for ref in refs:
            if ref.doc_id in seen:
                log.warning(
                    "edgar.duplicate_doc_id doc_id=%s keeping=%s dropping=%s",
                    ref.doc_id,
                    seen[ref.doc_id].accession,
                    ref.accession,
                )
                continue
            seen[ref.doc_id] = ref
        refs = list(seen.values())

        if not refs:
            log.warning(
                "edgar.no_filings ticker=%s cik=%s form=%s - the ticker may map to a "
                "registrant that does not file this form",
                ticker,
                cik,
                form,
            )
        log.info("edgar.filings ticker=%s form=%s found=%d", ticker, form, len(refs))
        return refs

    def fetch_document(self, ref: FilingRef) -> str:
        """Download the primary document HTML."""
        resp = self._get(ref.url)
        log.info("edgar.document doc_id=%s bytes=%d", ref.doc_id, len(resp.content))
        return resp.text
