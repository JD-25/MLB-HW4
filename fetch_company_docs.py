"""Download pre-cutoff SEC filings, point-in-time headers, and quarterly master indices."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from fetch_edgar import SecClient, extract_filings_df

EST_FORMS = ["10-K", "10-K/A", "20-F", "20-F/A", "40-F", "S-1/A", "S-1", "F-1/A", "F-1", "10-12B", "S-4", "F-4"]
IPO_FORMS = ["S-1/A", "F-1/A", "S-1", "F-1", "10-12B", "10-12B/A", "10-12G", "S-4/A", "S-4", "F-4/A", "F-4", "20-F", "10-K", "DRS"]


def pick_latest_filing(fdf: pd.DataFrame, forms_priority: list[str], cutoff_date: str, strict_lt: bool = False) -> pd.Series | None:
    """Pick the highest-priority most recent filing obeying the cutoff."""
    if fdf.empty or "form" not in fdf.columns:
        return None
    if strict_lt:
        sub = fdf[fdf["filingDate"] < cutoff_date]
    else:
        sub = fdf[fdf["filingDate"] <= cutoff_date]
    if sub.empty:
        return None
    # Prefer the most recent date among top registration/annual forms, breaking ties by priority
    for form in forms_priority:
        matches = sub[sub["form"] == form]
        if not matches.empty:
            return matches.sort_values(["filingDate", "accessionNumber"], ascending=[False, False]).iloc[0]
    return None


def main() -> None:
    client = SecClient()
    comp = pd.read_csv("data/companies.csv", dtype={"stock_id": str, "sec_cik": str})

    # 1. Fetch quarterly master indices for 2024 Q1 through 2026 Q1
    for yr, qtrs in [(2024, [1, 2, 3, 4]), (2025, [1, 2, 3, 4]), (2026, [1])]:
        for q in qtrs:
            url = f"https://www.sec.gov/Archives/edgar/full-index/{yr}/QTR{q}/master.idx"
            client.get_bytes(url, f"master_idx/{yr}_QTR{q}.idx")
    print("Master indices ready.")

    # 2. Resolve exact filings needed for production and historical backtests
    tasks = []
    manifest = []
    for _, row in comp.iterrows():
        sid = row["stock_id"]
        status = row["status"]
        ldate = row["listing_date"] if pd.notna(row["listing_date"]) else ""
        cik_pad = str(int(row["sec_cik"])).zfill(10)
        sub = client.get_submissions(row["sec_cik"])
        fdf = extract_filings_df(sub, client=client, min_date="2024-01-01")

        # Production snapshot
        if status == "ipo_2026":
            prod_f = pick_latest_filing(fdf, IPO_FORMS, ldate, strict_lt=True)
        elif status == "ipo_2025H2":
            prod_f = pick_latest_filing(fdf, EST_FORMS + IPO_FORMS, "2026-03-02", strict_lt=False)
        else:
            prod_f = pick_latest_filing(fdf, EST_FORMS, "2026-03-02", strict_lt=False)

        # Backtest snapshot 2025-06-30 (pre-IPO for ipo_2025H2, through 2025-06-30 for established)
        if status == "ipo_2025H2":
            bt06_f = pick_latest_filing(fdf, IPO_FORMS, ldate, strict_lt=True)
        elif status == "established":
            bt06_f = pick_latest_filing(fdf, EST_FORMS, "2025-06-30", strict_lt=False)
        else:
            bt06_f = prod_f

        # Backtest snapshot 2025-11-15
        if status == "ipo_2025H2":
            if ldate <= "2025-11-15":
                bt11_f = pick_latest_filing(fdf, EST_FORMS + IPO_FORMS, "2025-11-15", strict_lt=False)
            else:
                bt11_f = pick_latest_filing(fdf, IPO_FORMS, ldate, strict_lt=True)
        elif status == "established":
            bt11_f = pick_latest_filing(fdf, EST_FORMS, "2025-11-15", strict_lt=False)
        else:
            bt11_f = prod_f

        for snap, frow in [("prod", prod_f), ("bt06", bt06_f), ("bt11", bt11_f)]:
            assert frow is not None, f"Missing filing for {sid} {snap}"
            acc = str(frow["accessionNumber"])
            doc = str(frow["primaryDocument"])
            manifest.append(
                {
                    "stock_id": sid,
                    "sec_cik": cik_pad,
                    "status": status,
                    "listing_date": ldate,
                    "snapshot": snap,
                    "form": str(frow["form"]),
                    "filingDate": str(frow["filingDate"]),
                    "accessionNumber": acc,
                    "primaryDocument": doc,
                }
            )
            tasks.append((cik_pad, str(int(row["sec_cik"])), acc, doc))

    manifest_df = pd.DataFrame(manifest)
    Path("cache/edgar").mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv("cache/edgar/company_filing_manifest.csv", index=False)

    unique_tasks = sorted(set(tasks))
    print(f"Downloading {len(unique_tasks)} unique company filings and headers...")
    ok_docs = 0
    ok_hdrs = 0
    for idx, (cik_pad, cik_int, acc, doc) in enumerate(unique_tasks, 1):
        acc_nd = acc.replace("-", "")
        safe_doc = re.sub(r"[^A-Za-z0-9._-]", "_", doc)
        doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{doc}"
        hdr_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{acc}-index-headers.html"
        if client.get_bytes(doc_url, f"filings/{cik_pad}_{acc_nd}_{safe_doc}") is not None:
            ok_docs += 1
        if client.get_bytes(hdr_url, f"headers/{cik_pad}_{acc_nd}_hdr.html") is not None:
            ok_hdrs += 1
        if idx % 50 == 0:
            print(f"Progress {idx}/{len(unique_tasks)} (docs {ok_docs}, hdrs {ok_hdrs})")
    print(f"Done: docs {ok_docs}/{len(unique_tasks)}, hdrs {ok_hdrs}/{len(unique_tasks)}")


if __name__ == "__main__":
    main()

