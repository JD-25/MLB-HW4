"""Download and parse clean equity 13F-HR infotables for all 200 managers."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from fetch_edgar import SecClient, extract_filings_df

DEBT_RE_WORDS = ("NOTE", "NOTES", "BOND", "DEB", "CONV", "MTN", "PRN", "CALL", "PUT", "WRT", "WARRANT", "WT")


def pick_13f_row(fdf: pd.DataFrame, q_end: str, f_date: str) -> pd.Series | None:
    """Match original 13F-HR filing from filings.csv, skipping late amendments."""
    if fdf.empty or "form" not in fdf.columns:
        return None
    hr = fdf[(fdf["form"] == "13F-HR") & (fdf["reportDate"] == q_end) & (fdf["filingDate"] <= "2026-03-02")]
    if hr.empty:
        return None
    exact = hr[hr["filingDate"] == f_date]
    if not exact.empty:
        return exact.iloc[0]
    return hr.sort_values("filingDate").iloc[0]


def find_infotable_xml(index_bytes: bytes, primary_doc: str) -> str | None:
    """Locate the XML infotable filename from an EDGAR filing index.json."""
    data = json.loads(index_bytes.decode("utf-8"))
    items = data.get("directory", {}).get("item", [])
    primary_base = Path(primary_doc).name.lower() if primary_doc else "primary_doc.xml"
    cands = []
    for it in items:
        name = str(it.get("name", ""))
        low = name.lower()
        if not low.endswith(".xml"):
            continue
        if low == primary_base or "primary" in low or low == "filingsummary.xml":
            continue
        if low.startswith("r") and low[1:-4].isdigit():
            continue
        size = int(it.get("size") or 0)
        score = 1 if ("info" in low or "table" in low or "13f" in low) else 0
        cands.append((score, size, name))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][2]


def parse_infotable_xml(raw_xml: bytes, manager_id: str, quarter_end: str, filing_date: str) -> list[dict]:
    """Parse 13F XML infotable into cleaned equity records, dropping options."""
    rows = []
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        return rows

    for elem in root.iter():
        if elem.tag.split("}")[-1] != "infoTable":
            continue
        vals: dict[str, str] = {}
        shrs_amt = 0.0
        shrs_type = ""
        for child in elem:
            tag = child.tag.split("}")[-1]
            if tag == "shrsOrPrnAmt":
                for sub in child:
                    stag = sub.tag.split("}")[-1]
                    if stag == "sshPrnamt":
                        try:
                            shrs_amt = float((sub.text or "0").strip())
                        except ValueError:
                            shrs_amt = 0.0
                    elif stag == "sshPrnamtType":
                        shrs_type = (sub.text or "").strip().upper()
            else:
                vals[tag] = (child.text or "").strip()

        put_call = vals.get("putCall", "").strip().upper()
        if put_call:
            continue
        title = vals.get("titleOfClass", "").strip().upper()
        if shrs_type == "PRN" or any(tok in title.split() for tok in DEBT_RE_WORDS):
            continue
        cusip = vals.get("cusip", "").strip().upper()
        if not cusip:
            continue
        try:
            val_num = float(vals.get("value", "0").strip())
        except ValueError:
            val_num = 0.0
        rows.append(
            {
                "manager_id": manager_id,
                "quarter_end": quarter_end,
                "filing_date": filing_date,
                "cusip": cusip,
                "issuer_name": vals.get("nameOfIssuer", "").strip(),
                "title_of_class": title,
                "value_raw": val_num,
                "shares": shrs_amt,
            }
        )
    return rows


def main() -> None:
    client = SecClient()
    mgr = pd.read_csv("data/manager_info.csv", dtype={"manager_id": str, "sec_cik": str})
    fil = pd.read_csv("data/filings.csv", dtype={"manager_id": str})
    mgr_cik = mgr.set_index("manager_id")["sec_cik"].to_dict()

    all_rows = []
    matched = 0
    total = len(fil)
    for idx, frow in fil.sort_values(["quarter_end", "manager_id"], ascending=[False, True]).iterrows():
        mid = frow["manager_id"]
        q_end = frow["quarter_end"]
        f_date = frow["filing_date"]
        cik_str = mgr_cik[mid]
        cik_pad = str(int(cik_str)).zfill(10)
        cik_int = str(int(cik_str))
        sub_path = Path(f"cache/edgar/submissions/CIK{cik_pad}.json")
        if not sub_path.exists():
            continue
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        fdf = extract_filings_df(sub, client=None, min_date="2025-01-01")
        match = pick_13f_row(fdf, q_end, f_date)
        if match is None:
            continue

        acc = str(match["accessionNumber"])
        acc_nd = acc.replace("-", "")
        primary_doc = str(match["primaryDocument"])
        actual_fdate = str(match["filingDate"])

        idx_bytes = client.get_bytes(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/index.json",
            f"13f_idx/{mid}_{q_end}_{acc_nd}.json",
        )
        if idx_bytes is None:
            continue
        xml_name = find_infotable_xml(idx_bytes, primary_doc)
        if xml_name is None:
            continue
        xml_bytes = client.get_bytes(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{xml_name}",
            f"13f_xml/{mid}_{q_end}_{acc_nd}.xml",
        )
        if xml_bytes is None:
            continue
        parsed = parse_infotable_xml(xml_bytes, mid, q_end, actual_fdate)
        if parsed:
            all_rows.extend(parsed)
            matched += 1
        if matched % 50 == 0 and matched > 0:
            print(f"Parsed {matched}/{total} 13F filings, rows so far: {len(all_rows)}")

    df = pd.DataFrame(all_rows)
    # Aggregate split lines across sub-managers or discretion codes by (manager, quarter, cusip)
    agg = (
        df.groupby(["manager_id", "quarter_end", "filing_date", "cusip"], as_index=False)
        .agg(
            issuer_name=("issuer_name", "first"),
            title_of_class=("title_of_class", "first"),
            value_raw=("value_raw", "sum"),
            shares=("shares", "sum"),
        )
    )
    out_path = Path("cache/edgar/parsed_13f_2025.parquet")
    agg.to_parquet(out_path, index=False, compression="zstd")
    print(f"Finished 13F extraction: {matched}/{total} filings, {len(agg)} aggregated rows saved to {out_path}")


if __name__ == "__main__":
    main()

