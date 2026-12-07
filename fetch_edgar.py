"""Polite cached SEC EDGAR downloader and submissions auditor."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

USER_AGENT = "Jyotiraditya Dayal jyotiraditya.d.ug24@plaksha.edu.in"
CACHE_DIR = Path("cache/edgar")
MIN_INTERVAL = 0.16


class SecClient:
    """Rate-limited SEC EDGAR HTTP client with disk caching."""

    def __init__(self, cache_dir: Path = CACHE_DIR, min_interval: float = MIN_INTERVAL) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "gzip, deflate",
            }
        )

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_ts = time.monotonic()

    def get_bytes(self, url: str, rel_cache_path: str) -> bytes | None:
        """Fetch URL bytes with local cache and retry handling."""
        target = self.cache_dir / rel_cache_path
        if target.exists() and target.stat().st_size > 0:
            return target.read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(4):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=30)
                if resp.status_code == 200:
                    target.write_bytes(resp.content)
                    return resp.content
                if resp.status_code in (403, 404):
                    return None
                time.sleep(1.5 * (attempt + 1))
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))
        return None

    def get_submissions(self, cik: str | int) -> dict[str, Any] | None:
        """Fetch SEC submissions JSON for a CIK."""
        cik_pad = str(int(cik)).zfill(10)
        raw = self.get_bytes(
            f"https://data.sec.gov/submissions/CIK{cik_pad}.json",
            f"submissions/CIK{cik_pad}.json",
        )
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))


def extract_filings_df(sub: dict[str, Any], client: SecClient | None = None, min_date: str = "2024-01-01") -> pd.DataFrame:
    """Flatten recent and relevant archive filing tables from submissions JSON."""
    rows = []
    recent = sub.get("filings", {}).get("recent", {})
    if recent and recent.get("accessionNumber"):
        rows.append(pd.DataFrame(recent))

    for fmeta in sub.get("filings", {}).get("files", []):
        if fmeta.get("filingTo", "9999-99-99") >= min_date:
            fname = fmeta.get("name")
            if fname:
                local_p = CACHE_DIR / f"submissions/archive_{fname}"
                if client is not None:
                    raw = client.get_bytes(
                        f"https://data.sec.gov/submissions/{fname}",
                        f"submissions/archive_{fname}",
                    )
                elif local_p.exists():
                    raw = local_p.read_bytes()
                else:
                    raw = None
                if raw:
                    rows.append(pd.DataFrame(json.loads(raw.decode("utf-8"))))

    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df.drop_duplicates(subset=["accessionNumber"]).reset_index(drop=True)


def audit_submissions() -> None:
    """Fetch submissions JSONs for all 197 stocks and 200 managers and report coverage."""
    client = SecClient()
    comp = pd.read_csv("data/companies.csv", dtype={"stock_id": str, "sec_cik": str})
    mgr = pd.read_csv("data/manager_info.csv", dtype={"manager_id": str, "sec_cik": str})
    fil = pd.read_csv("data/filings.csv", dtype={"manager_id": str})

    preferred_ipo_forms = ["S-1/A", "F-1/A", "S-1", "F-1", "10-12B", "10-12B/A", "10-12G", "S-4/A", "S-4", "F-4/A", "F-4", "20-F", "10-K", "DRS"]
    preferred_est_forms = ["10-K", "10-K/A", "20-F", "20-F/A", "40-F", "S-1/A", "S-1", "F-1/A", "F-1", "10-12B", "S-4", "F-4"]

    missing_stocks = []
    ipo26_summary = []
    for idx, row in comp.iterrows():
        sub = client.get_submissions(row["sec_cik"])
        if sub is None:
            missing_stocks.append((row["stock_id"], row["company_name"], row["sec_cik"], row["status"]))
            continue
        fdf = extract_filings_df(sub, client=client, min_date="2024-01-01")
        if row["status"] == "ipo_2026":
            pre = fdf[fdf["filingDate"] < row["listing_date"]]
            avail = [f for f in preferred_ipo_forms if (pre["form"] == f).any()]
            if not avail:
                other = pre["form"].value_counts().head(5).to_dict()
                ipo26_summary.append((row["stock_id"], row["ticker"], row["listing_date"], "NONE_PREF", str(other), sub.get("sic", "")))
            else:
                top_form = avail[0]
                latest_dt = pre[pre["form"] == top_form]["filingDate"].max()
                ipo26_summary.append((row["stock_id"], row["ticker"], row["listing_date"], top_form, latest_dt, sub.get("sic", "")))
        else:
            cutoff = "2026-03-02"
            pre = fdf[fdf["filingDate"] <= cutoff]
            avail = [f for f in preferred_est_forms if (pre["form"] == f).any()]
            if not avail and row["status"] == "ipo_2025H2":
                avail = [f for f in preferred_ipo_forms if (pre["form"] == f).any()]
            if not avail:
                missing_stocks.append((row["stock_id"], row["company_name"], row["sec_cik"], row["status"]))

    print(f"Stocks submissions missing or without preferred forms: {len(missing_stocks)}")
    for item in missing_stocks[:20]:
        print(" ", item)

    ipo_df = pd.DataFrame(ipo26_summary, columns=["stock_id", "ticker", "listing_date", "best_form", "date_or_forms", "sic"])
    print("\nipo_2026 pre-listing form counts:")
    print(ipo_df["best_form"].value_counts())
    no_pref = ipo_df[ipo_df["best_form"] == "NONE_PREF"]
    if len(no_pref):
        print("\nipo_2026 with NONE_PREF:")
        print(no_pref.to_string(index=False))

    # Audit manager 13F-HR matching against filings.csv
    matched_filings = 0
    missing_mgr_filings = []
    for _, row in mgr.iterrows():
        mid = row["manager_id"]
        sub = client.get_submissions(row["sec_cik"])
        if sub is None:
            missing_mgr_filings.append((mid, "NO_SUB", ""))
            continue
        fdf = extract_filings_df(sub, client=client, min_date="2025-01-01")
        if fdf.empty or "form" not in fdf.columns:
            missing_mgr_filings.append((mid, "EMPTY_FDF", len(fil[fil["manager_id"] == mid])))
            continue
        hr = fdf[fdf["form"].isin(["13F-HR", "13F-HR/A"])]
        sub_fil = fil[fil["manager_id"] == mid]
        for _, frow in sub_fil.iterrows():
            m = hr[(hr["reportDate"] == frow["quarter_end"]) & (hr["filingDate"] == frow["filing_date"])]
            if len(m) > 0:
                matched_filings += 1
            else:
                m_alt = hr[hr["reportDate"] == frow["quarter_end"]]
                missing_mgr_filings.append((mid, frow["quarter_end"], frow["filing_date"], len(m_alt)))

    print(f"\nManager 13F exact matches: {matched_filings} / {len(fil)}")
    if missing_mgr_filings:
        print("Sample unmatched filings:", missing_mgr_filings[:10])


if __name__ == "__main__":
    audit_submissions()

