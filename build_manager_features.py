"""Build point-in-time manager features and full-13F CUSIP co-holding factors."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd, svd_flip

CORP_SUFFIX_RE = re.compile(
    r"\b(INCORPORATED|INC|CORPORATION|CORP|COMPANY|CO|LIMITED|LTD|PLC|LP|LLC|NV|SA|AG|SE|AB|GROUP|HLDGS|HOLDINGS|HOLDING|INTL|INTERNATIONAL|THE|CLASS|CL|SHS|ORD|ADS|ADR|COM|NEW)\b"
)
ADR_TITLE_RE = re.compile(r"\b(ADR|ADS|SPONSORED|ORD|SHS|DEP|GDR)\b", re.I)


def norm_issuer(name: str) -> str:
    s = re.sub(r"[^A-Z0-9\s]", " ", str(name).upper())
    s = CORP_SUFFIX_RE.sub(" ", s)
    return " ".join(s.split())


def load_completed_ipos() -> pd.DataFrame:
    """Extract 2024 through 2026-03-02 completed IPOs (S-1/F-1 plus 424B4) from master.idx."""
    rows = []
    for p in sorted(Path("cache/edgar/master_idx").glob("*.idx")):
        lines = p.read_text(encoding="latin-1", errors="ignore").splitlines()
        for ln in lines[10:]:
            parts = ln.split("|")
            if len(parts) == 5 and parts[2] in ("S-1", "F-1", "424B4"):
                rows.append((parts[0].zfill(10), parts[1], parts[2], parts[3]))
    df = pd.DataFrame(rows, columns=["cik", "name", "form", "date"])
    df = df[df["date"] <= "2026-03-02"]
    s1_ciks = set(df[df["form"].isin(["S-1", "F-1"])]["cik"])
    b4 = df[(df["form"] == "424B4") & (df["cik"].isin(s1_ciks))].sort_values("date").drop_duplicates("cik")
    b4["norm_name"] = b4["name"].map(norm_issuer)
    b4 = b4[b4["norm_name"].str.len() >= 4].reset_index(drop=True)
    return b4


def build_snapshot_manager_features(
    snap_name: str,
    base_q: str,
    cutoff_date: str,
    p13: pd.DataFrame,
    hold: pd.DataFrame,
    mgr: pd.DataFrame,
    comp: pd.DataFrame,
    ipo_master: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly leak-free manager features and CUSIP co-holding SVD for a snapshot."""
    mgr_ids = sorted(mgr["manager_id"].tolist())
    mgr_idx = {m: i for i, m in enumerate(mgr_ids)}

    sub13 = p13[(p13["quarter_end"] <= base_q) & (p13["filing_date"] <= cutoff_date)].copy()
    sub13["norm_name"] = sub13["issuer_name"].map(norm_issuer)

    # Completed IPOs public by base_q
    avail_ipos = ipo_master[ipo_master["date"] <= base_q]
    ipo_names = set(avail_ipos["norm_name"])
    # Exclude established mega-cap names from IPO flag in case of secondary 424B4s
    est_names = set(comp[comp["status"] == "established"]["company_name"].map(norm_issuer))
    ipo_names = ipo_names - est_names

    sub13["is_ipo_24_25"] = sub13["norm_name"].isin(ipo_names).astype(float)
    sub13["is_adr_title"] = sub13["title_of_class"].str.contains(ADR_TITLE_RE, na=False).astype(float)
    # Non-US CUSIP prefix (letter first character like G/N/Y/M/L/P) also signals foreign equity
    sub13["is_foreign_cusip"] = (~sub13["cusip"].str[0].str.isdigit()).astype(float)
    sub13["is_foreign"] = np.maximum(sub13["is_adr_title"], sub13["is_foreign_cusip"])

    # Compute latest available quarter portfolio stats per manager
    quarters = sorted(sub13["quarter_end"].unique())
    latest_q = quarters[-1]
    q_sub = sub13[sub13["quarter_end"] == latest_q].copy()
    q_tot = q_sub.groupby("manager_id")["value_raw"].transform("sum")
    q_sub["w"] = np.where(q_tot > 0, q_sub["value_raw"] / q_tot, 0.0)

    # Full-universe turnover across available quarters
    w_by_q = {}
    for q in quarters:
        qs = sub13[sub13["quarter_end"] == q].copy()
        tot = qs.groupby("manager_id")["value_raw"].transform("sum")
        qs["w"] = np.where(tot > 0, qs["value_raw"] / tot, 0.0)
        w_by_q[q] = qs

    # Full-universe CUSIP co-holding SVD across all quarters through cutoff
    cusip_mgr_cnt = sub13.groupby("cusip")["manager_id"].nunique()
    shared_cusips = sorted(cusip_mgr_cnt[cusip_mgr_cnt >= 3].index.tolist())
    cusip_idx = {c: j for j, c in enumerate(shared_cusips)}
    cmat = np.zeros((len(mgr_ids), len(shared_cusips)), dtype=np.float64)
    q_decay = {q: 0.8 ** (len(quarters) - 1 - idx) for idx, q in enumerate(quarters)}
    for _, r in sub13[sub13["cusip"].isin(cusip_idx)].iterrows():
        i = mgr_idx[r["manager_id"]]
        j = cusip_idx[r["cusip"]]
        cmat[i, j] += q_decay[r["quarter_end"]]

    # Log1p and L2 row-normed view plus raw binary count view
    u_raw, s_raw, vt_raw = randomized_svd(cmat, n_components=24, random_state=42)
    u_raw, _ = svd_flip(u_raw, vt_raw)
    cusip_svd = u_raw * np.sqrt(s_raw)[None, :]

    # Impute M195 (no EDGAR CIK rows) using nearest neighbor in supplied holdings
    hold_sub = hold[(hold["quarter_end"] <= base_q) & (hold["filing_date"] <= cutoff_date)]
    stk_ids = sorted(comp["stock_id"].tolist())
    stk_idx = {s: j for j, s in enumerate(stk_ids)}
    hmat = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float64)
    for _, r in hold_sub.iterrows():
        hmat[mgr_idx[r["manager_id"]], stk_idx[r["stock_id"]]] += q_decay.get(r["quarter_end"], 1.0)
    hmat_norm = hmat / np.maximum(np.linalg.norm(hmat, axis=1, keepdims=True), 1e-12)

    missing_13f_mgrs = set(mgr_ids) - set(q_sub["manager_id"].unique())
    for mid in missing_13f_mgrs:
        mi = mgr_idx[mid]
        sims = hmat_norm @ hmat_norm[mi]
        sims[mi] = -1.0
        top5 = np.argsort(-sims)[:5]
        cusip_svd[mi] = cusip_svd[top5].mean(axis=0)

    # Assemble scalar manager traits strictly on or before cutoff_date
    rows = []
    for mid in mgr_ids:
        mi = mgr_idx[mid]
        mq = q_sub[q_sub["manager_id"] == mid]
        # Fall back to supplied holdings if missing 13F
        if mq.empty:
            mh = hold_sub[(hold_sub["manager_id"] == mid) & (hold_sub["quarter_end"] == base_q)]
            n_pos = max(len(mh), 1)
            tot_val = float(mh["value_usd"].sum())
            hhi = 1.0 / n_pos
            adr_w = 0.0
            ipo_cnt = 0.0
            ipo_w = 0.0
        else:
            n_pos = len(mq)
            tot_val = float(mq["value_raw"].sum())
            hhi = float((mq["w"] ** 2).sum())
            adr_w = float((mq["w"] * mq["is_foreign"]).sum())
            # Count distinct 2024-25 IPOs across all quarters through cutoff
            mall = sub13[sub13["manager_id"] == mid]
            ipo_cnt = float(mall[mall["is_ipo_24_25"] > 0]["cusip"].nunique())
            ipo_w = float((mq["w"] * mq["is_ipo_24_25"]).sum())

        # Turnover across available quarters
        turns = []
        for q1, q2 in zip(quarters[:-1], quarters[1:]):
            a = w_by_q[q1]
            b = w_by_q[q2]
            ma = a[a["manager_id"] == mid].set_index("cusip")["w"]
            mb = b[b["manager_id"] == mid].set_index("cusip")["w"]
            if len(ma) > 0 and len(mb) > 0:
                idx_u = ma.index.union(mb.index)
                turns.append(0.5 * float(np.abs(ma.reindex(idx_u, fill_value=0.0) - mb.reindex(idx_u, fill_value=0.0)).sum()))
        turnover = float(np.mean(turns)) if turns else 0.15

        # Supplied holdings count and new-position rate
        mh_base = hold_sub[(hold_sub["manager_id"] == mid) & (hold_sub["quarter_end"] == base_q)]
        n_197 = len(mh_base)
        top197_ratio = n_197 / max(n_pos, 1)

        # Supplied ipo_2025H2 participation (0 during bt06 before ipo_2025H2 existed)
        if base_q >= "2025-09-30":
            ipo25_ids = set(comp[comp["status"] == "ipo_2025H2"]["stock_id"])
            h_ipo25 = hold_sub[(hold_sub["manager_id"] == mid) & (hold_sub["stock_id"].isin(ipo25_ids))]
            n_ipo25 = float(h_ipo25["stock_id"].nunique())
        else:
            n_ipo25 = 0.0

        rec = {
            "snapshot": snap_name,
            "manager_id": mid,
            "log_total_val": float(np.log1p(tot_val)),
            "log_n_pos": float(np.log1p(n_pos)),
            "log_avg_pos": float(np.log1p(tot_val / max(n_pos, 1))),
            "hhi": hhi,
            "adr_weight": adr_w,
            "turnover": turnover,
            "top197_ratio": float(min(top197_ratio, 1.0)),
            "log_ipo_24_25_cnt": float(np.log1p(ipo_cnt)),
            "ipo_24_25_weight": ipo_w,
            "log_ipo25_cnt": float(np.log1p(n_ipo25)),
            "n_13f_cusips": len(shared_cusips),
        }
        for k in range(cusip_svd.shape[1]):
            rec[f"cusip_svd_{k}"] = float(cusip_svd[mi, k])
        rows.append(rec)

    df_out = pd.DataFrame(rows)
    # Impute missing 13F scalar traits for M195 cleanly with median or nearest neighbor
    for mid in missing_13f_mgrs:
        mi = mgr_idx[mid]
        sims = hmat_norm @ hmat_norm[mi]
        sims[mi] = -1.0
        nbrs = [mgr_ids[idx] for idx in np.argsort(-sims)[:5]]
        for col in ["adr_weight", "turnover", "log_ipo_24_25_cnt", "ipo_24_25_weight"]:
            df_out.loc[df_out["manager_id"] == mid, col] = float(
                df_out[df_out["manager_id"].isin(nbrs)][col].mean()
            )
    return df_out


def main() -> None:
    p13 = pd.read_parquet("cache/edgar/parsed_13f_2025.parquet")
    comp = pd.read_csv("data/companies.csv", dtype=str)
    mgr = pd.read_csv("data/manager_info.csv", dtype=str)
    hold = pd.read_csv("data/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    hold = hold[hold["shares"] > 0].copy()
    ipo_master = load_completed_ipos()

    snaps = [
        ("prod", "2025-12-31", "2026-03-02"),
        ("bt06", "2025-06-30", "2025-08-29"),
        ("bt11", "2025-09-30", "2025-11-20"),
    ]
    all_dfs = []
    for snap_name, base_q, cutoff in snaps:
        df_s = build_snapshot_manager_features(snap_name, base_q, cutoff, p13, hold, mgr, comp, ipo_master)
        print(
            f"[{snap_name}] rows={len(df_s)} shared_cusips={df_s['n_13f_cusips'].iloc[0]} "
            f"nonzero_ipo24_25={(df_s['log_ipo_24_25_cnt']>0).sum()} nonzero_adr={(df_s['adr_weight']>0.01).sum()}"
        )
        all_dfs.append(df_s)

    full = pd.concat(all_dfs, ignore_index=True)
    full.to_parquet("cache/manager_features.parquet", index=False, compression="zstd")
    print("Saved cache/manager_features.parquet")


if __name__ == "__main__":
    main()

