"""Save a few real Schedule 13D/G and 13F-HR filings so their parsers can be written against what EDGAR serves.

Run by the operator, because the contact in the User-Agent is theirs to give:

    $env:EDGAR_USER_AGENT = "<app name> <your contact>"
    uv run python scripts/fetch_sec_samples.py

Writes the XML documents of each filing to ``state/disclosures/samples/<form>/<accession>/``. Nothing here
touches an order path; it reads public EDGAR pages at under 10 requests a second.
"""
from __future__ import annotations

import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx

FORMS = {"13dg": ["SCHEDULE 13D", "SCHEDULE 13G", "SCHEDULE 13D/A", "SCHEDULE 13G/A"], "13f": ["13F-HR"]}
PER_FORM = 2
OUT = Path("state/disclosures/samples")


def main() -> int:
    agent = os.environ.get("EDGAR_USER_AGENT", "").strip()
    if not agent or "your-contact" in agent:
        print("set EDGAR_USER_AGENT to a real descriptive User-Agent with a contact first", file=sys.stderr)
        return 2
    client = httpx.Client(timeout=30.0, headers={"User-Agent": agent}, follow_redirects=True)

    def get(url: str) -> httpx.Response:
        time.sleep(0.2)
        r = client.get(url)
        r.raise_for_status()
        return r

    # The daily index lists every filing of a day by form type; walk back to the latest day that has one.
    day = date.today()
    index = ""
    for _ in range(10):
        day -= timedelta(days=1)
        if day.weekday() >= 5:
            continue
        q = (day.month - 1) // 3 + 1
        r = client.get(f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{q}/form.{day:%Y%m%d}.idx")
        time.sleep(0.2)
        if r.status_code == 200:
            index = r.text
            break
    if not index:
        print("no daily index found", file=sys.stderr)
        return 1
    print("using the filings of", day)
    row = re.compile(r"^(?P<form>.+?)\s{2,}.*?\s(?P<cik>\d+)\s+\d{8}\s+edgar/data/\d+/(?P<acc>\d{10}-\d\d-\d{6})\.txt\s*$")
    for group, forms in FORMS.items():
        for form in forms:
            hits = [m for line in index.splitlines() if (m := row.match(line)) and m["form"].strip() == form]
            for m in hits[:PER_FORM]:
                cik, acc = m["cik"], m["acc"].replace("-", "")
                base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
                listing = get(base + "index.json").json()
                dest = OUT / group / f"{form.replace(' ', '_').replace('/', '-')}_{m['acc']}"
                dest.mkdir(parents=True, exist_ok=True)
                for item in listing["directory"]["item"]:
                    name = item["name"]
                    if name.lower().endswith(".xml") and int(item.get("size") or 0) < 3_000_000:
                        (dest / name).write_bytes(get(base + name).content)
                print("saved", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
