"""Offline deterministic generator for HW4 stocks.csv and managers.csv."""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd, svd_flip

SEED = 42
STYLE_DIM = 14
CIRCLE_R = 0.78
CW_CUSIP = 1.0
Q_DECAY = 0.85
BPR_WEIGHT = 0.75
PLS_COMPONENTS = 10
PCA_DIM = 32
SHRINK_K = 10.0


def set_deterministic() -> None:
    """Fix seeds across Python and NumPy for offline reproducibility."""
    random.seed(SEED)
    np.random.seed(SEED)


def row_norm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x / norms, norms


def sic_group_features(sic_series: pd.Series) -> np.ndarray:
    """Encode 4-digit SIC codes into 16 coarse sector indicators."""
    sics = pd.to_numeric(sic_series, errors="coerce").fillna(0).astype(int).to_numpy()
    groups = [
        (sics >= 100) & (sics <= 999),
        (sics >= 1000) & (sics <= 1499),
        (sics >= 1500) & (sics <= 1799),
        (sics >= 2000) & (sics <= 2799),
        (sics >= 2830) & (sics <= 2839),
        (sics >= 3840) & (sics <= 3859),
        (sics >= 2800) & (sics <= 3999)
        & ~((sics >= 2830) & (sics <= 2839))
        & ~((sics >= 3840) & (sics <= 3859))
        & ~((sics >= 3570) & (sics <= 3579))
        & ~((sics >= 3660) & (sics <= 3679)),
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
    """Fit PCA on training rows only with canonical svd_flip sign convention."""
    mean = x_train.mean(axis=0, keepdims=True)
    xc_tr = x_train - mean
    xc_all = x_all - mean
    k = min(n_comp, xc_tr.shape[0] - 1, xc_tr.shape[1])
    u, _, vt = randomized_svd(xc_tr, n_components=k, random_state=SEED)
    _, vt = svd_flip(u, vt)
    return xc_all @ vt.T


def build_stock_features(stock_ext: pd.DataFrame, warm_mask: np.ndarray) -> np.ndarray:
    """Combine PCA-compressed text embeddings with SIC and FPI metadata."""
    bge = np.vstack(stock_ext["emb_bge_base"].to_numpy()).astype(np.float64)
    e5 = np.vstack(stock_ext["emb_e5_large"].to_numpy()).astype(np.float64)
    bge, _ = row_norm(bge)
    e5, _ = row_norm(e5)
    raw_emb, _ = row_norm(np.hstack([bge, e5]))

    txt_pca = canonical_pca(raw_emb[warm_mask], raw_emb, PCA_DIM)
    txt_norm, _ = row_norm(txt_pca)
    sic_oh = sic_group_features(stock_ext["hdr_sic"])
    fpi = stock_ext["is_fpi"].to_numpy(dtype=np.float64)[:, None]
    raw_feats = np.hstack([txt_norm, 0.5 * sic_oh, 0.5 * fpi])

    scaler = StandardScaler()
    scaler.fit(raw_feats[warm_mask])
    return scaler.transform(raw_feats)


def build_holdings_matrix(
    hold_df: pd.DataFrame,
    mgr_ids: list[str],
    stk_ids: list[str],
    q_decay: float,
) -> np.ndarray:
    """Build recency-weighted manager by stock holdings matrix."""
    mgr_idx = {m: i for i, m in enumerate(mgr_ids)}
    stk_idx = {s: j for j, s in enumerate(stk_ids)}
    quarters = sorted(hold_df["quarter_end"].unique())
    qw = {q: q_decay ** (len(quarters) - 1 - idx) for idx, q in enumerate(quarters)}
    mat = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float64)
    for _, r in hold_df.iterrows():
        i = mgr_idx.get(r["manager_id"])
        j = stk_idx.get(r["stock_id"])
        if i is not None and j is not None:
            mat[i, j] += qw[r["quarter_end"]]
    return mat


def refine_warm_cosine_bpr(
    u_init: np.ndarray,
    v_init: np.ndarray,
    h_warm: np.ndarray,
    new_warm: np.ndarray,
    pop_groups: list[np.ndarray],
    tau: float = 6.0,
    w_new: float = 0.5,
    reg_u: float = 0.01,
    reg_v: float = 0.005,
    maxiter: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine warm embeddings with within-quartile cosine pairwise ranking loss."""
    n_mgr, dim = u_init.shape
    n_warm = v_init.shape[0]
    sz_u = n_mgr * dim
    pos_mask = h_warm > 0

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        u = theta[:sz_u].reshape(n_mgr, dim)
        v = theta[sz_u:].reshape(n_warm, dim)
        u_hat, u_n = row_norm(u)
        v_hat, v_n = row_norm(v)
        cos = u_hat @ v_hat.T

        loss = reg_u * float(((u - u_init) ** 2).sum()) + reg_v * float(((v - v_init) ** 2).sum())
        du_hat = np.zeros_like(u_hat)
        dv_hat = np.zeros_like(v_hat)

        for grp in pop_groups:
            if len(grp) < 2:
                continue
            c_g = cos[:, grp]
            h_g = pos_mask[:, grp]
            n_g = ~h_g
            diff = c_g[:, :, None] - c_g[:, None, :]
            pair_w = h_g[:, :, None].astype(np.float64) * n_g[:, None, :].astype(np.float64)
            nw_g = (new_warm[:, grp] > 0).astype(np.float64)
            pair_w = pair_w + w_new * (nw_g[:, :, None] * n_g[:, None, :].astype(np.float64))
            denom = max(pair_w.sum(), 1.0)
            z = -tau * diff
            sp = np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0))))
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
            loss += float((pair_w * sp).sum()) / denom
            d_diff = -tau * (pair_w * sig) / denom
            dc_g = d_diff.sum(axis=2) - d_diff.sum(axis=1)
            du_hat += dc_g @ v_hat[grp]
            dv_hat[grp] += dc_g.T @ u_hat

        du = (du_hat - u_hat * (u_hat * du_hat).sum(axis=1, keepdims=True)) / u_n + 2.0 * reg_u * (u - u_init)
        dv = (dv_hat - v_hat * (v_hat * dv_hat).sum(axis=1, keepdims=True)) / v_n + 2.0 * reg_v * (v - v_init)
        return loss, np.concatenate([du.ravel(), dv.ravel()])

    th0 = np.concatenate([u_init.ravel(), v_init.ravel()])
    res = minimize(loss_and_grad, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-8})
    return res.x[:sz_u].reshape(n_mgr, dim), res.x[sz_u:].reshape(n_warm, dim)


def compute_propensity_z(mgr_ext: pd.DataFrame) -> np.ndarray:
    """Compute standardized pre-cutoff IPO participation propensity."""
    cols = ["log_ipo_24_25_cnt", "ipo_24_25_weight", "turnover", "adr_weight", "log_ipo25_cnt"]
    weights = [1.0, 0.5, 0.5, 0.3, 1.0]
    z_sum = np.zeros(len(mgr_ext), dtype=np.float64)
    for col, w in zip(cols, weights):
        vals = mgr_ext[col].to_numpy(dtype=np.float64)
        z_sum += w * (vals - vals.mean()) / max(vals.std(), 1e-9)
    t_val = 1.0 - mgr_ext["top197_ratio"].to_numpy(dtype=np.float64)
    z_sum += 0.4 * (t_val - t_val.mean()) / max(t_val.std(), 1e-9)
    z_sum -= z_sum.mean()
    z_sum /= max(z_sum.std(), 1e-9)
    return z_sum


def generate_tables(data_dir: str = "data", ext_path: str = "external.parquet", out_dir: str = ".") -> None:
    """Fit unified 16D shared embedding space offline and write stocks.csv and managers.csv."""
    set_deterministic()

    comp = pd.read_csv(f"{data_dir}/companies.csv", dtype={"stock_id": str}).sort_values("stock_id").reset_index(drop=True)
    mgr = pd.read_csv(f"{data_dir}/manager_info.csv", dtype={"manager_id": str}).sort_values("manager_id").reset_index(drop=True)
    hold = pd.read_csv(f"{data_dir}/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    # Enforce 2026-03-02 public cutoff and exclude zero-share artifacts
    hold = hold[(hold["filing_date"] <= "2026-03-02") & (hold["shares"] > 0)].copy()

    ext = pd.read_parquet(ext_path)
    stock_ext = (
        ext[ext["entity_type"] == "stock"]
        .rename(columns={"entity_id": "stock_id"})
        .sort_values("stock_id")
        .reset_index(drop=True)
    )
    mgr_ext = (
        ext[ext["entity_type"] == "manager"]
        .rename(columns={"entity_id": "manager_id"})
        .sort_values("manager_id")
        .reset_index(drop=True)
    )
    assert stock_ext["stock_id"].tolist() == comp["stock_id"].tolist()
    assert mgr_ext["manager_id"].tolist() == mgr["manager_id"].tolist()

    mgr_ids = mgr["manager_id"].tolist()
    stk_ids = comp["stock_id"].tolist()

    m_full = build_holdings_matrix(hold, mgr_ids, stk_ids, q_decay=Q_DECAY)
    warm_mask = m_full.sum(axis=0) > 0
    warm_idx = np.where(warm_mask)[0]
    hw = m_full[:, warm_idx]

    # Identify Q4 2025 newly initiated holdings to align warm cosine refinement
    h_q13 = hold[hold["quarter_end"] <= "2025-09-30"]
    h_q4 = hold[hold["quarter_end"] == "2025-12-31"]
    m_q13 = build_holdings_matrix(h_q13, mgr_ids, stk_ids, q_decay=1.0)[:, warm_idx]
    m_q4 = build_holdings_matrix(h_q4, mgr_ids, stk_ids, q_decay=1.0)[:, warm_idx]
    new_warm = np.maximum(m_q4 - (m_q13 > 0).astype(np.float64), 0.0)

    cmat = mgr_ext[[f"cusip_svd_{k}" for k in range(24)]].to_numpy(dtype=np.float64)
    scale = np.linalg.norm(hw) / max(np.linalg.norm(cmat), 1e-12)
    jmat = np.hstack([hw, CW_CUSIP * scale * cmat])

    u, s, vt = randomized_svd(jmat, n_components=STYLE_DIM, random_state=SEED)
    u, vt = svd_flip(u, vt)
    u_svd = u * np.sqrt(s)[None, :]
    vw_svd = vt[:, : len(warm_idx)].T * np.sqrt(s)[None, :]

    pop_w = (hw > 0).sum(axis=0)
    pop_ord = np.argsort(pop_w, kind="mergesort")
    pop_groups = [arr for arr in np.array_split(pop_ord, 4)]
    u_bpr, vw_bpr = refine_warm_cosine_bpr(u_svd, vw_svd, hw, new_warm, pop_groups)

    u_style = (1.0 - BPR_WEIGHT) * u_svd + BPR_WEIGHT * u_bpr
    vw_style = (1.0 - BPR_WEIGHT) * vw_svd + BPR_WEIGHT * vw_bpr

    sf = build_stock_features(stock_ext, warm_mask)
    pls = PLSRegression(n_components=PLS_COMPONENTS)
    pls.fit(sf[warm_idx], vw_style)
    v_content = pls.predict(sf)

    # Empirical Bayes shrinkage: ipo_2026 uses pure content; sparse 2025H2 shrinks toward content
    cnt = (hw > 0).sum(axis=0).astype(np.float64)
    gam = cnt / (cnt + SHRINK_K)
    v_style = v_content.copy()
    v_style[warm_idx] = gam[:, None] * vw_style + (1.0 - gam)[:, None] * v_content[warm_idx]

    # Attach exact-norm 2D IPO propensity circle for ipo_2026 cold-start listings
    u_unit, _ = row_norm(u_style)
    v_unit, _ = row_norm(v_style)
    prop_z = compute_propensity_z(mgr_ext)
    cos_t = np.tanh(prop_z)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))

    u_final = np.hstack(
        [
            np.sqrt(1.0 - CIRCLE_R ** 2) * u_unit,
            (CIRCLE_R * cos_t)[:, None],
            (CIRCLE_R * sin_t)[:, None],
        ]
    )
    cold_mask = (comp["status"] == "ipo_2026").to_numpy()
    v_final = np.zeros((len(stk_ids), STYLE_DIM + 2), dtype=np.float64)
    v_final[:, :STYLE_DIM] = v_unit
    v_final[cold_mask, :STYLE_DIM] = np.sqrt(1.0 - CIRCLE_R ** 2) * v_unit[cold_mask]
    v_final[cold_mask, STYLE_DIM] = CIRCLE_R

    # Normalize all final 16D vectors cleanly to unit norm
    u_final, _ = row_norm(u_final)
    v_final, _ = row_norm(v_final)

    dim_cols = [f"d{j}" for j in range(1, 17)]
    stocks_df = pd.concat([comp[["stock_id"]], pd.DataFrame(v_final, columns=dim_cols)], axis=1)
    managers_df = pd.concat([mgr[["manager_id"]], pd.DataFrame(u_final, columns=dim_cols)], axis=1)

    os.makedirs(out_dir, exist_ok=True)
    stocks_df.to_csv(os.path.join(out_dir, "stocks.csv"), index=False, encoding="utf-8", float_format="%.10f")
    managers_df.to_csv(os.path.join(out_dir, "managers.csv"), index=False, encoding="utf-8", float_format="%.10f")


if __name__ == "__main__":
    generate_tables()
