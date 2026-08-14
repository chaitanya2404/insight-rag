"""HTML -> text, and text -> `Item N` sections.

10-K filings are real XHTML, not scanned images, so BeautifulSoup+lxml gets
clean text with no OCR.

The parsing trap this module exists to solve: a naive `Item N` regex finds
roughly twice as many matches as there are real sections, because every 10-K
opens with a table of contents that lists each Item by name. Taking the *last*
occurrence of each label skips the TOC and lands in the document body.
"""

from __future__ import annotations

import hashlib
import logging
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from ..types import Section

log = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Canonical 10-K item labels. Order matters: sections are reconstructed by
# slicing between consecutive body offsets, so this must be document order.
ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Selected Financial Data",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

# "Item 1A." / "ITEM 7 -" / "Item  9B". Non-breaking spaces are common in EDGAR
# HTML and survive extraction, so \s must cover \xa0 (it does, under re.UNICODE).
_ITEM_RE = re.compile(
    r"(?:^|\n)\s*item\s*(\d{1,2}[A-C]?)\s*[.:—–-]?\s",
    re.IGNORECASE,
)


def html_to_text(html: str) -> str:
    """Extract readable text from filing HTML.

    Parsed with `features="xml"` because filings are XHTML; bs4 warns loudly
    otherwise. Script/style are dropped, whitespace is collapsed, and blank
    lines are squeezed so the Item regex sees predictable line starts.
    """
    soup = BeautifulSoup(html, features="xml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")

    text = text.replace("\xa0", " ").replace("​", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line for line in lines if line))


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_item_offsets(text: str) -> dict[str, int]:
    """Return {item_label: body_offset}, skipping the table of contents.

    Strategy: collect every match per label, then keep the last one. The TOC
    entries cluster in the first few thousand characters; the body occurrence
    is always later. `str.lower()`-normalised labels are uppercased so "1a"
    and "1A" collapse to one key.
    """
    last: dict[str, int] = {}
    for match in _ITEM_RE.finditer(text):
        label = match.group(1).upper()
        if label not in ITEM_TITLES:
            continue
        last[label] = match.start()

    if not last:
        return {}

    # Guard against a filing whose TOC is the only place an item appears
    # (happens for incorporated-by-reference items). Those become tiny
    # sections and are dropped downstream by min_section_tokens.
    ordered = sorted(last.items(), key=lambda kv: kv[1])
    log.debug("extract.items found=%d first_offset=%d", len(ordered), ordered[0][1])
    return dict(ordered)


def split_sections(text: str) -> list[Section]:
    """Slice the document into `Item N` sections in document order.

    Each section runs from its own offset to the next section's offset, so the
    union of all sections covers the document body with no overlap.

    `start_char`/`end_char` bound the *stored* body: the regex match starts at
    the newline before `Item N`, and the body is stripped, so the leading and
    trailing whitespace is discounted. Otherwise every chunk offset derived
    from a section is shifted by the strip delta.
    """
    offsets = find_item_offsets(text)
    if not offsets:
        log.warning("extract.no_items chars=%d", len(text))
        return []

    ordered = sorted(offsets.items(), key=lambda kv: kv[1])
    sections: list[Section] = []
    for i, (item, start) in enumerate(ordered):
        end = ordered[i + 1][1] if i + 1 < len(ordered) else len(text)
        raw = text[start:end]
        body = raw.strip()
        if not body:
            continue
        body_start = start + (len(raw) - len(raw.lstrip()))
        sections.append(
            Section(
                item=item,
                title=ITEM_TITLES[item],
                text=body,
                start_char=body_start,
                end_char=body_start + len(body),
            )
        )
    return sections
