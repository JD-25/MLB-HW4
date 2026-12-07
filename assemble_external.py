"""Assemble strictly production-cutoff external.parquet with full SEC source citations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_edgar import extract_filings_df
from fetch_manager_13f import pick_13f_row


def main() -> None:
    comp = pd.read_csv("data/companies.csv", dtype=str)
    mgr = pd.read_csv("data/manager_info.csv", dtype=str)
    fil = pd.read_csv("data/filings.csv", dtype=str)

    docs = pd.read_parquet("cache/parsed_company_docs.parquet")
    embs = pd.read_parquet("cache/doc_embeddings.parquet")
    mfeats = pd.read_parquet("cache/manager_features.parquet")

    # 1. Production stock rows strictly respecting 2026-03-02 and < listing_date
    prod_docs = docs[docs["snapshot"] == "prod"].sort_values("stock_id").reset_index(drop=True)
    prod_docs = prod_docs.merge(
        embs[["sec_cik", "accessionNumber", "emb_bge_base", "emb_e5_large"]],
        on=["sec_cik", "accessionNumber"],
        how="left",
    )
    assert len(prod_docs) == 197
    assert prod_docs["emb_bge_base"].isna().sum() == 0
    assert prod_docs["emb_e5_large"].isna().sum() == 0
    non_ipo26 = prod_docs[prod_docs["status"] != "ipo_2026"]
    assert (non_ipo26["filingDate"] <= "2026-03-02").all()
    ipo26 = prod_docs[prod_docs["status"] == "ipo_2026"]
    assert (ipo26["filingDate"] < ipo26["listing_date"]).all()
    assert (ipo26["hdr_filing_date"] < ipo26["listing_date"]).all()

    stock_rows = pd.DataFrame(
        {
            "entity_type": "stock",
            "entity_id": prod_docs["stock_id"],
            "sec_cik": prod_docs["sec_cik"],
            "source_form": prod_docs["form"],
            "source_accession": prod_docs["accessionNumber"],
            "source_filing_date": prod_docs["filingDate"],
            "hdr_sic": prod_docs["hdr_sic"],
            "is_fpi": prod_docs["is_fpi"].astype(np.int32),
            "emb_bge_base": [np.asarray(x, dtype=np.float32).tolist() for x in prod_docs["emb_bge_base"]],
            "emb_e5_large": [np.asarray(x, dtype=np.float32).tolist() for x in prod_docs["emb_e5_large"]],
        }
    )

    # 2. Production manager rows with exact 2025-12-31 13F-HR citations
    prod_mf = mfeats[mfeats["snapshot"] == "prod"].sort_values("manager_id").reset_index(drop=True)
    mgr_cik = mgr.set_index("manager_id")["sec_cik"].to_dict()
    fil_q4 = fil[fil["quarter_end"] == "2025-12-31"].set_index("manager_id")["filing_date"].to_dict()

    mgr_forms, mgr_accs, mgr_fdates = [], [], []
    for mid in prod_mf["manager_id"]:
        cik_pad = str(int(mgr_cik[mid])).zfill(10)
        sub_p = Path(f"cache/edgar/submissions/CIK{cik_pad}.json")
        fdate_target = fil_q4.get(mid, "2026-02-27")
        acc, frm, fdt = "", "13F-HR_imputed", fdate_target
        if sub_p.exists():
            sub = json.loads(sub_p.read_text(encoding="utf-8"))
            fdf = extract_filings_df(sub, client=None, min_date="2025-01-01")
            m = pick_13f_row(fdf, "2025-12-31", fdate_target)
            if m is not None:
                acc = str(m["accessionNumber"])
                frm = str(m["form"])
                fdt = str(m["filingDate"])
        assert fdt <= "2026-03-02", f"Manager {mid} filing {fdt} past cutoff"
        mgr_forms.append(frm)
        mgr_accs.append(acc)
        mgr_fdates.append(fdt)

    mgr_scalar_cols = ["log_ipo_24_25_cnt", "ipo_24_25_weight", "turnover", "adr_weight", "top197_ratio", "log_ipo25_cnt"]
    svd_cols = [f"cusip_svd_{k}" for k in range(24)]

    mgr_rows = pd.DataFrame(
        {
            "entity_type": "manager",
            "entity_id": prod_mf["manager_id"],
            "sec_cik": [str(int(mgr_cik[m])).zfill(10) for m in prod_mf["manager_id"]],
            "source_form": mgr_forms,
            "source_accession": mgr_accs,
            "source_filing_date": mgr_fdates,
            "hdr_sic": "",
            "is_fpi": np.int32(0),
        }
    )
    for col in mgr_scalar_cols + svd_cols:
        mgr_rows[col] = prod_mf[col].astype(np.float32)

    for col in mgr_scalar_cols + svd_cols:
        stock_rows[col] = np.float32(0.0)
    mgr_rows["emb_bge_base"] = [None] * len(mgr_rows)
    mgr_rows["emb_e5_large"] = [None] * len(mgr_rows)

    combined = pd.concat([stock_rows, mgr_rows], ignore_index=True)
    out_path = Path("external.parquet")
    combined.to_parquet(out_path, index=False, compression="zstd")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({len(combined)} rows, {size_mb:.2f} MB)")
    assert size_mb < 100.0
    mgr_only = combined[combined["entity_type"] == "manager"]
    assert (mgr_only["source_filing_date"] <= "2026-03-02").all()


if __name__ == "__main__":
    main()
