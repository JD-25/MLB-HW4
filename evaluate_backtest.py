"""Leakage-free historical evaluation harness mirroring HW4 Tests 1, 2, and 3."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def cosine_matrix(managers_mat: np.ndarray, stocks_mat: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between managers (N, D) and stocks (M, D)."""
    u_norm = np.linalg.norm(managers_mat, axis=1, keepdims=True)
    v_norm = np.linalg.norm(stocks_mat, axis=1, keepdims=True)
    u_unit = managers_mat / np.maximum(u_norm, 1e-12)
    v_unit = stocks_mat / np.maximum(v_norm, 1e-12)
    return u_unit @ v_unit.T


def exact_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank AUC with ties counted as 0.5."""
    pos_mask = labels.astype(bool)
    n_pos = int(pos_mask.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[pos_mask].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_clean_data(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load supplied CSVs with canonical sorted IDs."""
    companies = pd.read_csv(f"{data_dir}/companies.csv", dtype={"stock_id": str, "ticker": str, "sec_cik": str})
    managers = pd.read_csv(f"{data_dir}/manager_info.csv", dtype={"manager_id": str, "sec_cik": str})
    filings = pd.read_csv(f"{data_dir}/filings.csv", dtype={"manager_id": str})
    holdings = pd.read_csv(f"{data_dir}/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    # Exclude zero-share artifact rows from positive holdings
    holdings = holdings[holdings["shares"] > 0].copy()
    return companies, managers, filings, holdings


def eval_test1_and_test2(
    cos_mat: np.ndarray,
    manager_ids: list[str],
    stock_ids: list[str],
    companies: pd.DataFrame,
    filings: pd.DataFrame,
    holdings: pd.DataFrame,
    target_stock_ids: list[str],
) -> dict[str, float]:
    """Evaluate Test 1 and Test 2 on IPOs using first quarter-end on or after listing_date."""
    mgr_idx = {mid: i for i, mid in enumerate(manager_ids)}
    stk_idx = {sid: j for j, sid in enumerate(stock_ids)}

    sub_comp = companies[companies["stock_id"].isin(target_stock_ids)].copy()
    sub_comp["first_q"] = np.where(sub_comp["listing_date"] <= "2025-09-30", "2025-09-30", "2025-12-31")

    qualified = []
    t1_aucs = []
    holders_by_stock = {}
    filers_by_stock = {}

    for _, row in sub_comp.sort_values("stock_id").iterrows():
        sid = row["stock_id"]
        q_end = row["first_q"]
        s_col = stk_idx[sid]
        filers = sorted(set(filings[filings["quarter_end"] == q_end]["manager_id"]) & set(mgr_idx))
        held = set(holdings[(holdings["stock_id"] == sid) & (holdings["quarter_end"] == q_end)]["manager_id"]) & set(filers)
        if len(held) < 3 or len(held) == len(filers):
            continue

        f_rows = np.array([mgr_idx[m] for m in filers], dtype=int)
        labels = np.array([1 if m in held else 0 for m in filers], dtype=int)
        auc = exact_auc(cos_mat[f_rows, s_col], labels)
        if not np.isnan(auc):
            qualified.append(sid)
            t1_aucs.append(auc)
            holders_by_stock[sid] = held
            filers_by_stock[sid] = set(filers)

    t2_pair_scores = []
    n_comparisons = 0
    for idx_a in range(len(qualified)):
        sid_a = qualified[idx_a]
        col_a = stk_idx[sid_a]
        for idx_b in range(idx_a + 1, len(qualified)):
            sid_b = qualified[idx_b]
            col_b = stk_idx[sid_b]
            common_filers = filers_by_stock[sid_a] & filers_by_stock[sid_b]
            only_a = sorted((holders_by_stock[sid_a] - holders_by_stock[sid_b]) & common_filers)
            only_b = sorted((holders_by_stock[sid_b] - holders_by_stock[sid_a]) & common_filers)
            if not only_a or not only_b:
                continue
            rows_a = np.array([mgr_idx[m] for m in only_a], dtype=int)
            rows_b = np.array([mgr_idx[m] for m in only_b], dtype=int)
            diff_a = (cos_mat[rows_a, col_a] - cos_mat[rows_a, col_b])[:, None]
            diff_b = (cos_mat[rows_b, col_a] - cos_mat[rows_b, col_b])[None, :]
            margin = diff_a - diff_b
            wins = (margin > 0).astype(float) + 0.5 * (margin == 0).astype(float)
            t2_pair_scores.append(float(wins.mean()))
            n_comparisons += margin.size

    return {
        "test1_auc": float(np.mean(t1_aucs)) if t1_aucs else np.nan,
        "test2_score": float(np.mean(t2_pair_scores)) if t2_pair_scores else np.nan,
        "n_listings": float(len(qualified)),
        "n_pairs": float(len(t2_pair_scores)),
        "n_comparisons": float(n_comparisons),
    }


def eval_test3(
    cos_mat: np.ndarray,
    manager_ids: list[str],
    stock_ids: list[str],
    companies: pd.DataFrame,
    filings: pd.DataFrame,
    holdings: pd.DataFrame,
    base_quarter: str,
    target_quarter: str,
) -> dict[str, float]:
    """Evaluate Test 3 within popularity quartiles on newly initiated positions."""
    mgr_idx = {mid: i for i, mid in enumerate(manager_ids)}
    stk_idx = {sid: j for j, sid in enumerate(stock_ids)}

    trading_mask = (companies["status"] == "established") | (
        (companies["status"] == "ipo_2025H2") & (companies["listing_date"] <= base_quarter)
    )
    trading_ids = sorted(companies.loc[trading_mask, "stock_id"].tolist())

    h0 = holdings[(holdings["quarter_end"] == base_quarter) & (holdings["stock_id"].isin(trading_ids))]
    h1 = holdings[(holdings["quarter_end"] == target_quarter) & (holdings["stock_id"].isin(trading_ids))]
    target_filers = sorted(set(filings[filings["quarter_end"] == target_quarter]["manager_id"]) & set(mgr_idx))

    held0_by_mgr: dict[str, set[str]] = {m: set() for m in manager_ids}
    for m, s in zip(h0["manager_id"], h0["stock_id"]):
        if m in held0_by_mgr:
            held0_by_mgr[m].add(s)

    held1_by_mgr: dict[str, set[str]] = {m: set() for m in manager_ids}
    for m, s in zip(h1["manager_id"], h1["stock_id"]):
        if m in held1_by_mgr:
            held1_by_mgr[m].add(s)

    # Count new holders in target_quarter among target filers who did not hold at base_quarter
    new_holder_counts: dict[str, int] = {s: 0 for s in trading_ids}
    for m in target_filers:
        for s in held1_by_mgr[m] - held0_by_mgr[m]:
            if s in new_holder_counts:
                new_holder_counts[s] += 1

    qualified_stocks = sorted([s for s, cnt in new_holder_counts.items() if cnt >= 3])
    if len(qualified_stocks) < 4:
        return {"test3_auc": np.nan, "n_stocks": float(len(qualified_stocks)), "n_investors": 0.0}

    pop_counts = h0.groupby("stock_id")["manager_id"].nunique().to_dict()
    pop_sorted = sorted(qualified_stocks, key=lambda s: (pop_counts.get(s, 0), s))
    groups = [list(arr) for arr in np.array_split(np.array(pop_sorted, dtype=object), 4)]
    group_cols = [np.array([stk_idx[s] for s in grp], dtype=int) for grp in groups]
    group_sids = groups

    investor_aucs = []
    for m in target_filers:
        m_row = mgr_idx[m]
        already = held0_by_mgr[m]
        target_set = held1_by_mgr[m]
        grp_aucs = []
        for g_sids, g_cols in zip(group_sids, group_cols):
            cand_cols = []
            cand_labels = []
            for sid, col in zip(g_sids, g_cols):
                if sid in already:
                    continue
                cand_cols.append(col)
                cand_labels.append(1 if sid in target_set else 0)
            if len(cand_cols) < 3:
                continue
            labels_arr = np.array(cand_labels, dtype=int)
            if labels_arr.min() == labels_arr.max():
                continue
            auc = exact_auc(cos_mat[m_row, np.array(cand_cols, dtype=int)], labels_arr)
            if not np.isnan(auc):
                grp_aucs.append(auc)
        if grp_aucs:
            investor_aucs.append(float(np.mean(grp_aucs)))

    return {
        "test3_auc": float(np.mean(investor_aucs)) if investor_aucs else np.nan,
        "n_stocks": float(len(qualified_stocks)),
        "n_investors": float(len(investor_aucs)),
    }


def evaluate_all_splits(
    managers_df: pd.DataFrame,
    stocks_df: pd.DataFrame,
    data_dir: str = "data",
) -> dict[str, float]:
    """Compute historical Test 1, Test 2, and Test 3 metrics from embedding tables."""
    companies, _, filings, holdings = load_clean_data(data_dir)
    dim_cols = [f"d{j}" for j in range(1, 17)]
    m_sorted = managers_df.sort_values("manager_id").reset_index(drop=True)
    s_sorted = stocks_df.sort_values("stock_id").reset_index(drop=True)
    cos_mat = cosine_matrix(
        m_sorted[dim_cols].to_numpy(dtype=np.float64),
        s_sorted[dim_cols].to_numpy(dtype=np.float64),
    )
    mids = m_sorted["manager_id"].tolist()
    sids = s_sorted["stock_id"].tolist()

    ipo25_ids = companies[companies["status"] == "ipo_2025H2"]["stock_id"].tolist()
    t12 = eval_test1_and_test2(cos_mat, mids, sids, companies, filings, holdings, ipo25_ids)
    t3_q2q4 = eval_test3(cos_mat, mids, sids, companies, filings, holdings, "2025-06-30", "2025-12-31")
    t3_q3q4 = eval_test3(cos_mat, mids, sids, companies, filings, holdings, "2025-09-30", "2025-12-31")
    t3_q2q3 = eval_test3(cos_mat, mids, sids, companies, filings, holdings, "2025-06-30", "2025-09-30")

    composite = float(np.mean([t12["test1_auc"], t12["test2_score"], t3_q2q4["test3_auc"]]))
    return {
        "val_t1": t12["test1_auc"],
        "val_t2": t12["test2_score"],
        "val_t3_q2q4": t3_q2q4["test3_auc"],
        "val_t3_q3q4": t3_q3q4["test3_auc"],
        "val_t3_q2q3": t3_q2q3["test3_auc"],
        "composite_mean": composite,
        "n_ipo25_listings": t12["n_listings"],
        "n_ipo25_pairs": t12["n_pairs"],
    }


def eval_coldstart_established_t12(
    cos_mat: np.ndarray,
    manager_ids: list[str],
    stock_ids: list[str],
    filings: pd.DataFrame,
    holdings: pd.DataFrame,
    eval_stock_ids: list[str],
    quarter_end: str = "2025-12-31",
) -> dict[str, float]:
    """Evaluate cold-start Test 1 and Test 2 on held-out established stocks."""
    mgr_idx = {mid: i for i, mid in enumerate(manager_ids)}
    stk_idx = {sid: j for j, sid in enumerate(stock_ids)}
    filers = sorted(set(filings[filings["quarter_end"] == quarter_end]["manager_id"]) & set(mgr_idx))
    f_rows = np.array([mgr_idx[m] for m in filers], dtype=int)
    filer_set = set(filers)

    t1_aucs = []
    holders_map = {}
    qualified = []
    for sid in sorted(eval_stock_ids):
        col = stk_idx[sid]
        held = set(holdings[(holdings["stock_id"] == sid) & (holdings["quarter_end"] == quarter_end)]["manager_id"]) & filer_set
        if len(held) < 3 or len(held) == len(filers):
            continue
        labels = np.array([1 if m in held else 0 for m in filers], dtype=int)
        auc = exact_auc(cos_mat[f_rows, col], labels)
        if not np.isnan(auc):
            t1_aucs.append(auc)
            holders_map[sid] = held
            qualified.append(sid)

    t2_scores = []
    for i1 in range(len(qualified)):
        s1 = qualified[i1]
        c1 = stk_idx[s1]
        for i2 in range(i1 + 1, len(qualified)):
            s2 = qualified[i2]
            c2 = stk_idx[s2]
            only1 = sorted(holders_map[s1] - holders_map[s2])
            only2 = sorted(holders_map[s2] - holders_map[s1])
            if not only1 or not only2:
                continue
            r1 = np.array([mgr_idx[m] for m in only1], dtype=int)
            r2 = np.array([mgr_idx[m] for m in only2], dtype=int)
            margin = (cos_mat[r1, c1] - cos_mat[r1, c2])[:, None] - (cos_mat[r2, c1] - cos_mat[r2, c2])[None, :]
            t2_scores.append(float(((margin > 0).astype(float) + 0.5 * (margin == 0).astype(float)).mean()))

    return {
        "est_t1": float(np.mean(t1_aucs)) if t1_aucs else np.nan,
        "est_t2": float(np.mean(t2_scores)) if t2_scores else np.nan,
    }

