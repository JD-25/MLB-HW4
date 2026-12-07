"""Benchmark embedding models and ablations across leak-free 2025 backtest splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd, svd_flip

from evaluate_backtest import (
    cosine_matrix,
    eval_coldstart_established_t12,
    eval_test1_and_test2,
    eval_test3,
    load_clean_data,
)


def sic_group_features(sic_series: pd.Series) -> np.ndarray:
    """Create coarse Fama-French style industry indicators from 4-digit SIC codes."""
    sics = pd.to_numeric(sic_series, errors="coerce").fillna(0).astype(int).to_numpy()
    groups = [
        (sics >= 100) & (sics <= 999),
        (sics >= 1000) & (sics <= 1499),
        (sics >= 1500) & (sics <= 1799),
        (sics >= 2000) & (sics <= 2799),
        (sics >= 2830) & (sics <= 2839),
        (sics >= 3840) & (sics <= 3859),
        (sics >= 2800) & (sics <= 3999) & ~((sics >= 2830) & (sics <= 2839)) & ~((sics >= 3840) & (sics <= 3859)) & ~((sics >= 3570) & (sics <= 3579)) & ~((sics >= 3660) & (sics <= 3679)),
        ((sics >= 3570) & (sics <= 3579)) | ((sics >= 3660) & (sics <= 3679)) | (sics == 3674),
        (sics >= 4000) & (sics <= 4899),
        (sics >= 4900) & (sics <= 4999),
        (sics >= 5000) & (sics <= 5999),
        (sics >= 6000) & (sics <= 6299),
        (sics >= 6300) & (sics <= 6499),
        (sics >= 6500) & (sics <= 6799),
        (sics >= 7370) & (sics <= 7379),
        (sics >= 7000) & (sics <= 8999) & ~((sics >= 7370) & (sics <= 7379)),
    ]
    return np.column_stack([g.astype(np.float64) for g in groups])


def canonical_pca(x_train: np.ndarray, x_all: np.ndarray, n_comp: int) -> np.ndarray:
    """Fit PCA on training rows only and apply canonical svd_flip."""
    mean = x_train.mean(axis=0, keepdims=True)
    xc_tr = x_train - mean
    xc_all = x_all - mean
    k = min(n_comp, xc_tr.shape[0] - 1, xc_tr.shape[1])
    u, s, vt = randomized_svd(xc_tr, n_components=k, random_state=42)
    _, vt = svd_flip(u, vt)
    return xc_all @ vt.T


def build_stock_features(
    snap_docs: pd.DataFrame,
    doc_embs: pd.DataFrame,
    emb_keys: list[str],
    train_mask: np.ndarray,
    pca_dim: int = 32,
) -> np.ndarray:
    """Assemble strictly train-fitted PCA text features plus SIC and FPI indicators."""
    merged = snap_docs.sort_values("stock_id").merge(doc_embs, on=["sec_cik", "accessionNumber"], how="left")
    parts = []
    for key in emb_keys:
        mat = np.vstack(merged[f"emb_{key}"].to_numpy()).astype(np.float64)
        # Re-normalize before concatenation
        mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        parts.append(mat)
    raw_emb = np.hstack(parts) if len(parts) > 1 else parts[0]
    raw_emb = raw_emb / np.maximum(np.linalg.norm(raw_emb, axis=1, keepdims=True), 1e-12)

    txt_pca = canonical_pca(raw_emb[train_mask], raw_emb, n_comp=pca_dim)
    txt_norm = txt_pca / np.maximum(np.linalg.norm(txt_pca, axis=1, keepdims=True), 1e-12)

    sic_oh = sic_group_features(merged["hdr_sic"])
    fpi = merged["is_fpi"].to_numpy(dtype=np.float64)[:, None]
    raw_feats = np.hstack([txt_norm, 0.5 * sic_oh, 0.5 * fpi])

    scaler = StandardScaler()
    scaler.fit(raw_feats[train_mask])
    return scaler.transform(raw_feats)


def build_holdings_matrix(
    hold_sub: pd.DataFrame,
    mgr_ids: list[str],
    stk_ids: list[str],
    q_decay: float = 0.8,
) -> np.ndarray:
    """Construct recency-weighted manager by stock holdings matrix."""
    mgr_idx = {m: i for i, m in enumerate(mgr_ids)}
    stk_idx = {s: j for j, s in enumerate(stk_ids)}
    quarters = sorted(hold_sub["quarter_end"].unique())
    qw = {q: q_decay ** (len(quarters) - 1 - k) for k, q in enumerate(quarters)}
    mat = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float64)
    for _, r in hold_sub.iterrows():
        i = mgr_idx.get(r["manager_id"])
        j = stk_idx.get(r["stock_id"])
        if i is not None and j is not None:
            mat[i, j] += qw[r["quarter_end"]]
    return mat


def fit_svd_ridge_model(
    hold_mat: np.ndarray,
    warm_mask: np.ndarray,
    stock_feats: np.ndarray,
    mgr_feats_df: pd.DataFrame,
    style_dim: int = 16,
    cusip_weight: float = 0.0,
    ps: float = 0.5,
    shrink_k: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit joint SVD on warm holdings (plus optional 13F CUSIP SVD) and Ridge cold-start."""
    warm_idx = np.where(warm_mask)[0]
    h_warm = hold_mat[:, warm_idx]

    if cusip_weight > 0.0:
        svd_cols = [f"cusip_svd_{k}" for k in range(24)]
        c_mat = mgr_feats_df.sort_values("manager_id")[svd_cols].to_numpy(dtype=np.float64)
        # Scale full-13F factor energy to match warm holdings scale
        scale = np.linalg.norm(h_warm) / max(np.linalg.norm(c_mat), 1e-12)
        joint_mat = np.hstack([h_warm, cusip_weight * scale * c_mat])
    else:
        joint_mat = h_warm

    u, s, vt = randomized_svd(joint_mat, n_components=style_dim, random_state=42)
    u, vt = svd_flip(u, vt)
    u_vec = u * (s ** ps)[None, :]
    v_warm = vt[:, : len(warm_idx)].T * (s ** (1.0 - ps))[None, :]

    # Fit Ridge from stock content features to warm stock embeddings
    alphas = np.logspace(-1, 4, 25)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(stock_feats[warm_idx], v_warm)
    v_content = ridge.predict(stock_feats)

    # Empirical Bayes blend: cold-start stocks use pure content, warm stocks blend by holder count
    holder_cnt = (hold_mat > 0).sum(axis=0).astype(np.float64)
    v_all = v_content.copy()
    if shrink_k >= 0:
        gamma = holder_cnt[warm_idx] / (holder_cnt[warm_idx] + shrink_k)
        v_all[warm_idx] = gamma[:, None] * v_warm + (1.0 - gamma)[:, None] * v_content[warm_idx]
    else:
        v_all[warm_idx] = v_warm
    return u_vec, v_all


def apply_ipo_circle(
    u_style: np.ndarray,
    v_style: np.ndarray,
    cold_mask: np.ndarray,
    prop_z: np.ndarray,
    r: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Attach exact-norm 2D IPO propensity circle without distorting Tests 2 and 3."""
    u_unit = u_style / np.maximum(np.linalg.norm(u_style, axis=1, keepdims=True), 1e-12)
    v_unit = v_style / np.maximum(np.linalg.norm(v_style, axis=1, keepdims=True), 1e-12)

    if r == 0.0 or beta == 0.0:
        # Pad or keep native 16D
        if u_unit.shape[1] == 16:
            return u_unit, v_unit
        pad_u = np.zeros((len(u_unit), 16 - u_unit.shape[1]), dtype=np.float64)
        pad_v = np.zeros((len(v_unit), 16 - v_unit.shape[1]), dtype=np.float64)
        return np.hstack([u_unit, pad_u]), np.hstack([v_unit, pad_v])

    cos_t = np.tanh(prop_z)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))
    u_out = np.hstack(
        [
            np.sqrt(1.0 - r ** 2) * u_unit,
            (r * cos_t)[:, None],
            (r * sin_t)[:, None],
        ]
    )
    v_out = np.zeros((len(v_unit), u_out.shape[1]), dtype=np.float64)
    v_out[:, : v_unit.shape[1]] = v_unit
    v_out[cold_mask, : v_unit.shape[1]] = np.sqrt(1.0 - beta ** 2) * v_unit[cold_mask]
    v_out[cold_mask, v_unit.shape[1]] = beta
    return u_out, v_out


def compute_propensity_z(mgr_feats_df: pd.DataFrame, include_ipo25: bool = False) -> np.ndarray:
    """Compute standardized pre-cutoff IPO participation propensity."""
    df = mgr_feats_df.sort_values("manager_id").reset_index(drop=True)
    cols = ["log_ipo_24_25_cnt", "ipo_24_25_weight", "turnover", "adr_weight"]
    weights = [1.0, 0.5, 0.5, 0.3]
    if include_ipo25:
        cols.append("log_ipo25_cnt")
        weights.append(1.0)
    z_sum = np.zeros(len(df), dtype=np.float64)
    for col, w in zip(cols, weights):
        vals = df[col].to_numpy(dtype=np.float64)
        sd = max(vals.std(), 1e-9)
        z_sum += w * (vals - vals.mean()) / sd
    z_sum -= z_sum.mean()
    z_sum /= max(z_sum.std(), 1e-9)
    return z_sum


def run_benchmark() -> None:
    comp, mgr, fil, hold = load_clean_data("data")
    docs = pd.read_parquet("cache/parsed_company_docs.parquet")
    embs = pd.read_parquet("cache/doc_embeddings.parquet")
    mfeats = pd.read_parquet("cache/manager_features.parquet")

    mgr_ids = sorted(mgr["manager_id"].tolist())
    stk_ids = sorted(comp["stock_id"].tolist())
    est_mask = (comp.sort_values("stock_id")["status"] == "established").to_numpy()
    ipo25_mask = (comp.sort_values("stock_id")["status"] == "ipo_2025H2").to_numpy()
    ipo25_ids = comp[comp["status"] == "ipo_2025H2"]["stock_id"].tolist()

    # Split A: Q1-Q2 2025 training (filed through 2025-08-29) predicting ipo_2025H2 and Q2 to Q4 Test 3
    h_q12 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30"]) & (hold["filing_date"] <= "2025-08-29")]
    mat_q12 = build_holdings_matrix(h_q12, mgr_ids, stk_ids, q_decay=0.8)
    docs_bt06 = docs[docs["snapshot"] == "bt06"].sort_values("stock_id").reset_index(drop=True)
    mf_bt06 = mfeats[mfeats["snapshot"] == "bt06"].sort_values("manager_id").reset_index(drop=True)

    # Split B: Q1-Q3 2025 training (filed through 2025-11-20) predicting Q3 to Q4 Test 3
    h_q123 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30", "2025-09-30"]) & (hold["filing_date"] <= "2025-11-20")]
    mat_q123 = build_holdings_matrix(h_q123, mgr_ids, stk_ids, q_decay=0.85)
    docs_bt11 = docs[docs["snapshot"] == "bt11"].sort_values("stock_id").reset_index(drop=True)
    mf_bt11 = mfeats[mfeats["snapshot"] == "bt11"].sort_values("manager_id").reset_index(drop=True)
    warm_q3_mask = (mat_q123.sum(axis=0) > 0)

    avail = [k for k in ["bge_base", "gte_base", "e5_large"] if f"emb_{k}" in embs.columns]
    combos = [[k] for k in avail]
    if len(avail) >= 2:
        combos.append(avail[:2])
    if len(avail) >= 3:
        combos.append(avail)

    print("=== Model & Embedding Ablations on Leak-Free 2025 Splits ===", flush=True)
    for emb_keys in combos:
        for cw in [0.0, 0.3, 0.6]:
            for r_circle in [0.0, 0.35, 0.50]:
                sdim = 16 if r_circle == 0.0 else 14
                sf_06 = build_stock_features(docs_bt06, embs, emb_keys, est_mask, pca_dim=32)
                u06, v06 = fit_svd_ridge_model(mat_q12, est_mask, sf_06, mf_bt06, style_dim=sdim, cusip_weight=cw, shrink_k=10.0)
                pz06 = compute_propensity_z(mf_bt06, include_ipo25=False)
                u06_f, v06_f = apply_ipo_circle(u06, v06, ipo25_mask, pz06, r=r_circle, beta=r_circle)
                cos06 = cosine_matrix(u06_f, v06_f)
                t12 = eval_test1_and_test2(cos06, mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)
                t3_24 = eval_test3(cos06, mgr_ids, stk_ids, comp, fil, hold, "2025-06-30", "2025-12-31")

                # Also check Q3->Q4 Test 3
                sf_11 = build_stock_features(docs_bt11, embs, emb_keys, warm_q3_mask, pca_dim=32)
                u11, v11 = fit_svd_ridge_model(mat_q123, warm_q3_mask, sf_11, mf_bt11, style_dim=sdim, cusip_weight=cw, shrink_k=10.0)
                pz11 = compute_propensity_z(mf_bt11, include_ipo25=True)
                u11_f, v11_f = apply_ipo_circle(u11, v11, np.zeros(len(stk_ids), dtype=bool), pz11, r=r_circle, beta=r_circle)
                t3_34 = eval_test3(cosine_matrix(u11_f, v11_f), mgr_ids, stk_ids, comp, fil, hold, "2025-09-30", "2025-12-31")

                comp_score = np.mean([t12["test1_auc"], t12["test2_score"], t3_24["test3_auc"]])
                tag = "+".join(emb_keys)
                print(
                    f"{tag:26s} cw={cw:.1f} r={r_circle:.2f} | "
                    f"T1={t12['test1_auc']:.4f} T2={t12['test2_score']:.4f} "
                    f"T3(2->4)={t3_24['test3_auc']:.4f} T3(3->4)={t3_34['test3_auc']:.4f} | Mean={comp_score:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    run_benchmark()

