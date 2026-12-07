"""Comprehensive multi-split ablation and L-BFGS-B cosine metric learning suite."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd, svd_flip

from evaluate_backtest import (
    cosine_matrix,
    eval_coldstart_established_t12,
    eval_test1_and_test2,
    eval_test3,
    load_clean_data,
)
from run_experiments import (
    apply_ipo_circle,
    build_holdings_matrix,
    build_stock_features,
    compute_propensity_z,
)


def row_norm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nrm = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x / nrm, nrm


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - m)
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def train_cosine_lbfgs(
    u_init: np.ndarray,
    v_warm_init: np.ndarray,
    x_warm: np.ndarray,
    h_warm: np.ndarray,
    h_new_warm: np.ndarray,
    gamma_warm: np.ndarray,
    tau: float = 8.0,
    w_col_cold: float = 1.0,
    w_row_cold: float = 0.6,
    w_row_warm: float = 1.0,
    w_new_warm: float = 0.6,
    reg_u: float = 0.05,
    reg_w: float = 0.05,
    reg_dv: float = 0.05,
    maxiter: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize cosine InfoNCE losses jointly over U, W_content, and warm residual dV."""
    n_mgr, dim = u_init.shape
    n_warm, p_dim = x_warm.shape

    # Initialize W_content via Ridge on u_init/v_warm_init and residual dV
    reg = RidgeCV(alphas=np.logspace(-1, 3, 15)).fit(x_warm, v_warm_init)
    w_init = reg.coef_.T.copy()
    dv_init = v_warm_init - x_warm @ w_init

    # Normalize target distributions
    p_row = h_warm / np.maximum(h_warm.sum(axis=1, keepdims=True), 1e-12)
    valid_row = (h_warm.sum(axis=1) > 0).astype(np.float64)[:, None]
    p_row_den = max(valid_row.sum(), 1.0)

    p_col = (h_warm / np.maximum(h_warm.sum(axis=0, keepdims=True), 1e-12)).T
    valid_col = (h_warm.sum(axis=0) > 0).astype(np.float64)[:, None]
    p_col_den = max(valid_col.sum(), 1.0)

    has_new = (h_new_warm.sum(axis=1) > 0).astype(np.float64)[:, None]
    p_new = h_new_warm / np.maximum(h_new_warm.sum(axis=1, keepdims=True), 1e-12)
    p_new_den = max(has_new.sum(), 1.0)

    sz_u = n_mgr * dim
    sz_w = p_dim * dim

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = theta[:sz_u].reshape(n_mgr, dim)
        w = theta[sz_u : sz_u + sz_w].reshape(p_dim, dim)
        dv = theta[sz_u + sz_w :].reshape(n_warm, dim)
        return u, w, dv

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        u, w, dv = unpack(theta)
        u_hat, u_nrm = row_norm(u)
        vc = x_warm @ w
        vc_hat, vc_nrm = row_norm(vc)
        vw = vc + gamma_warm[:, None] * dv
        vw_hat, vw_nrm = row_norm(vw)

        # Warm cosine matrix (managers x warm_stocks)
        lw = (u_hat @ vw_hat.T) * tau
        sw_r = softmax_rows(lw)
        loss_rw = -float((valid_row * p_row * np.log(np.maximum(sw_r, 1e-12))).sum()) / p_row_den
        dlw_r = valid_row * (sw_r - p_row) / p_row_den

        # New additions cosine loss on warm stocks
        if w_new_warm > 0.0 and p_new_den > 0.0:
            loss_nw = -float((has_new * p_new * np.log(np.maximum(sw_r, 1e-12))).sum()) / p_new_den
            dlw_n = has_new * (sw_r - p_new) / p_new_den
        else:
            loss_nw = 0.0
            dlw_n = np.zeros_like(lw)

        dlw = w_row_warm * dlw_r + w_new_warm * dlw_n
        du_hat_w = (dlw @ vw_hat) * tau
        dvw_hat = (dlw.T @ u_hat) * tau

        # Cold-start cosine matrix (managers x warm_stocks using vc_hat only)
        lc = (u_hat @ vc_hat.T) * tau
        sc_r = softmax_rows(lc)
        loss_rc = -float((valid_row * p_row * np.log(np.maximum(sc_r, 1e-12))).sum()) / p_row_den
        dlc_r = valid_row * (sc_r - p_row) / p_row_den

        sc_c = softmax_rows(lc.T)
        loss_cc = -float((valid_col * p_col * np.log(np.maximum(sc_c, 1e-12))).sum()) / p_col_den
        dlc_c = (valid_col * (sc_c - p_col) / p_col_den).T

        dlc = w_row_cold * dlc_r + w_col_cold * dlc_c
        du_hat_c = (dlc @ vc_hat) * tau
        dvc_hat = (dlc.T @ u_hat) * tau

        du_hat = du_hat_w + du_hat_c
        du = (du_hat - u_hat * (u_hat * du_hat).sum(axis=1, keepdims=True)) / u_nrm
        dvw = (dvw_hat - vw_hat * (vw_hat * dvw_hat).sum(axis=1, keepdims=True)) / vw_nrm
        dvc = dvw + (dvc_hat - vc_hat * (vc_hat * dvc_hat).sum(axis=1, keepdims=True)) / vc_nrm

        dw = x_warm.T @ dvc
        ddv = dvw * gamma_warm[:, None]

        # Regularization anchoring U to initial full-13F collaborative space
        loss_reg = reg_u * float(((u - u_init) ** 2).sum()) + reg_w * float((w ** 2).sum()) + reg_dv * float((dv ** 2).sum())
        du += 2.0 * reg_u * (u - u_init)
        dw += 2.0 * reg_w * w
        ddv += 2.0 * reg_dv * dv

        total_loss = w_row_warm * loss_rw + w_new_warm * loss_nw + w_row_cold * loss_rc + w_col_cold * loss_cc + loss_reg
        grad = np.concatenate([du.ravel(), dw.ravel(), ddv.ravel()])
        return total_loss, grad

    theta0 = np.concatenate([u_init.ravel(), w_init.ravel(), dv_init.ravel()])
    res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-8})
    return unpack(res.x)


def eval_5fold_ipo25(
    docs_df: pd.DataFrame,
    embs: pd.DataFrame,
    mfeats_df: pd.DataFrame,
    comp: pd.DataFrame,
    fil: pd.DataFrame,
    hold: pd.DataFrame,
    emb_keys: list[str],
    pca_dim: int = 32,
    cw: float = 0.8,
    mapper: str = "pls",
    pls_comp: int = 10,
    r_circle: float = 0.70,
    use_lbfgs: bool = False,
) -> dict[str, float]:
    """Run 5-fold CV across the 53 ipo_2025H2 stocks, mimicking production training."""
    mgr_ids = sorted(mfeats_df["manager_id"].tolist())
    stk_ids = sorted(comp["stock_id"].tolist())
    comp_s = comp.sort_values("stock_id").reset_index(drop=True)
    est_mask = (comp_s["status"] == "established").to_numpy()
    ipo25_idx = np.where(comp_s["status"] == "ipo_2025H2")[0]

    # Use Q1-Q4 2025 holdings (masking held-out IPO fold completely per fold)
    mat_full = build_holdings_matrix(hold, mgr_ids, stk_ids, q_decay=0.85)
    hold_q13 = hold[hold["quarter_end"] <= "2025-09-30"]
    hold_q4 = hold[hold["quarter_end"] == "2025-12-31"]
    mat_q13 = build_holdings_matrix(hold_q13, mgr_ids, stk_ids, q_decay=0.85)
    mat_q4_only = build_holdings_matrix(hold_q4, mgr_ids, stk_ids, q_decay=1.0)
    mat_new = np.maximum(mat_q4_only - (mat_q13 > 0).astype(np.float64), 0.0)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    sdim = 14 if r_circle > 0 else 16

    oof_v = np.zeros((len(stk_ids), 16), dtype=np.float64)
    # Accumulate average manager vector across folds for clean scoring
    oof_u_list = []
    fold_t1, fold_t2 = [], []

    for tr_pos, va_pos in kf.split(ipo25_idx):
        va_s_idx = ipo25_idx[va_pos]
        tr_ipo_idx = ipo25_idx[tr_pos]
        train_mask = est_mask.copy()
        train_mask[tr_ipo_idx] = True
        # Only include IPOs that actually had holdings in 2025 in SVD warm set
        warm_mask = train_mask & (mat_full.sum(axis=0) > 0)
        warm_idx = np.where(warm_mask)[0]

        sf = build_stock_features(docs_df, embs, emb_keys, warm_mask, pca_dim=pca_dim)
        h_w = mat_full[:, warm_idx]
        c_mat = mfeats_df.sort_values("manager_id")[[f"cusip_svd_{k}" for k in range(24)]].to_numpy(dtype=np.float64)
        scale = np.linalg.norm(h_w) / max(np.linalg.norm(c_mat), 1e-12)
        jmat = np.hstack([h_w, cw * scale * c_mat]) if cw > 0 else h_w
        u, s, vt = randomized_svd(jmat, n_components=sdim, random_state=42)
        u, vt = svd_flip(u, vt)
        u_vec = u * np.sqrt(s)[None, :]
        v_w = vt[:, : len(warm_idx)].T * np.sqrt(s)[None, :]

        if use_lbfgs:
            cnt = (mat_full[:, warm_idx] > 0).sum(axis=0).astype(np.float64)
            gam = cnt / (cnt + 8.0)
            u_vec, w_c, _ = train_cosine_lbfgs(
                u_vec, v_w, sf[warm_idx], h_w, mat_new[:, warm_idx], gam, maxiter=100
            )
            v_c = sf @ w_c
        elif mapper == "pls":
            pls = PLSRegression(n_components=min(sdim, pls_comp)).fit(sf[warm_idx], v_w)
            v_c = pls.predict(sf)
        else:
            reg = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(sf[warm_idx], v_w)
            v_c = reg.predict(sf)

        pz = compute_propensity_z(mfeats_df, include_ipo25=False)
        cold_fold = np.zeros(len(stk_ids), dtype=bool)
        cold_fold[va_s_idx] = True
        uf, vf = apply_ipo_circle(u_vec, v_c, cold_fold, pz, r=r_circle, beta=r_circle)
        cos_f = cosine_matrix(uf, vf)
        va_sids = [stk_ids[j] for j in va_s_idx]
        res_f = eval_test1_and_test2(cos_f, mgr_ids, stk_ids, comp, fil, hold, va_sids)
        if not np.isnan(res_f["test1_auc"]):
            fold_t1.append(res_f["test1_auc"])
        if not np.isnan(res_f["test2_score"]):
            fold_t2.append(res_f["test2_score"])
        oof_v[va_s_idx] = vf[va_s_idx]
        oof_u_list.append(uf)

    # Global OOF T1 and T2 across all 22 qualified H2 IPOs
    u_mean = np.mean(oof_u_list, axis=0)
    cos_oof = cosine_matrix(u_mean, oof_v)
    ipo25_sids = [stk_ids[j] for j in ipo25_idx]
    oof_res = eval_test1_and_test2(cos_oof, mgr_ids, stk_ids, comp, fil, hold, ipo25_sids)
    return {"oof_t1": oof_res["test1_auc"], "oof_t2": oof_res["test2_score"], "fold_t1": float(np.mean(fold_t1)), "fold_t2": float(np.mean(fold_t2))}


def main() -> None:
    comp, mgr, fil, hold = load_clean_data("data")
    docs = pd.read_parquet("cache/parsed_company_docs.parquet")
    embs = pd.read_parquet("cache/doc_embeddings.parquet")
    mfeats = pd.read_parquet("cache/manager_features.parquet")

    mgr_ids = sorted(mgr["manager_id"].tolist())
    stk_ids = sorted(comp["stock_id"].tolist())
    comp_s = comp.sort_values("stock_id").reset_index(drop=True)
    est_mask = (comp_s["status"] == "established").to_numpy()
    ipo25_mask = (comp_s["status"] == "ipo_2025H2").to_numpy()
    ipo25_ids = comp[comp["status"] == "ipo_2025H2"]["stock_id"].tolist()

    avail = [k for k in ["bge_base", "gte_base", "e5_large"] if f"emb_{k}" in embs.columns]
    print("Available embeddings:", avail, flush=True)

    # 1. Compare mappers and L-BFGS-B on bt06 + bt11 + 5-fold ipo25 CV
    h_q12 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30"]) & (hold["filing_date"] <= "2025-08-29")]
    mat_q12 = build_holdings_matrix(h_q12, mgr_ids, stk_ids, q_decay=0.8)
    h_q1 = hold[(hold["quarter_end"] == "2025-03-31") & (hold["filing_date"] <= "2025-08-29")]
    h_q2 = hold[(hold["quarter_end"] == "2025-06-30") & (hold["filing_date"] <= "2025-08-29")]
    mat_new_12 = np.maximum(build_holdings_matrix(h_q2, mgr_ids, stk_ids, 1.0) - (build_holdings_matrix(h_q1, mgr_ids, stk_ids, 1.0) > 0).astype(float), 0.0)

    docs_06 = docs[docs["snapshot"] == "bt06"].sort_values("stock_id").reset_index(drop=True)
    mf_06 = mfeats[mfeats["snapshot"] == "bt06"].sort_values("manager_id").reset_index(drop=True)
    docs_11 = docs[docs["snapshot"] == "bt11"].sort_values("stock_id").reset_index(drop=True)
    mf_11 = mfeats[mfeats["snapshot"] == "bt11"].sort_values("manager_id").reset_index(drop=True)
    docs_prod = docs[docs["snapshot"] == "prod"].sort_values("stock_id").reset_index(drop=True)
    mf_prod = mfeats[mfeats["snapshot"] == "prod"].sort_values("manager_id").reset_index(drop=True)

    h_q123 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30", "2025-09-30"]) & (hold["filing_date"] <= "2025-11-20")]
    mat_q123 = build_holdings_matrix(h_q123, mgr_ids, stk_ids, q_decay=0.85)
    warm_q3 = (mat_q123.sum(axis=0) > 0)

    print("\n=== Test 1(r) unimodal curve on PLS cw=0.8 ===", flush=True)
    sf_06 = build_stock_features(docs_06, embs, avail[:2], est_mask, pca_dim=32)
    w_est = np.where(est_mask)[0]
    c06 = mf_06[[f"cusip_svd_{k}" for k in range(24)]].to_numpy(dtype=np.float64)
    sc06 = np.linalg.norm(mat_q12[:, w_est]) / max(np.linalg.norm(c06), 1e-12)
    u06, s06, vt06 = randomized_svd(np.hstack([mat_q12[:, w_est], 0.8 * sc06 * c06]), n_components=14, random_state=42)
    u06, vt06 = svd_flip(u06, vt06)
    u_b = u06 * np.sqrt(s06)[None, :]
    v_w = vt06[:, :len(w_est)].T * np.sqrt(s06)[None, :]
    v_c = PLSRegression(n_components=10).fit(sf_06[w_est], v_w).predict(sf_06)
    v_b = v_c.copy()
    v_b[w_est] = v_w
    pz06 = compute_propensity_z(mf_06, include_ipo25=False)
    for r in [0.0, 0.35, 0.50, 0.65, 0.72, 0.78, 0.84, 0.90]:
        uf, vf = apply_ipo_circle(u_b, v_b, ipo25_mask, pz06, r=r, beta=r)
        cm = cosine_matrix(uf, vf)
        t12 = eval_test1_and_test2(cm, mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)
        t324 = eval_test3(cm, mgr_ids, stk_ids, comp, fil, hold, "2025-06-30", "2025-12-31")
        print(f"  r={r:.2f} -> T1={t12['test1_auc']:.4f} T2={t12['test2_score']:.4f} T3(2->4)={t324['test3_auc']:.4f}")

    print("\n=== PLS n_components & L-BFGS-B Cosine Metric Learning ===", flush=True)
    for n_pls in [6, 8, 10, 12, 14]:
        v_c_p = PLSRegression(n_components=n_pls).fit(sf_06[w_est], v_w).predict(sf_06)
        v_p = v_c_p.copy()
        v_p[w_est] = v_w
        uf, vf = apply_ipo_circle(u_b, v_p, ipo25_mask, pz06, r=0.72, beta=0.72)
        cm = cosine_matrix(uf, vf)
        t12 = eval_test1_and_test2(cm, mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)
        oof = eval_5fold_ipo25(docs_06, embs, mf_prod, comp, fil, hold, avail[:2], pls_comp=n_pls, r_circle=0.72, use_lbfgs=False)
        print(f"  PLS({n_pls:2d}) | bt06 T1={t12['test1_auc']:.4f} T2={t12['test2_score']:.4f} | 5fold-OOF T1={oof['oof_t1']:.4f} T2={oof['oof_t2']:.4f}")

    for reg_u, reg_w, reg_dv in [(0.05, 0.05, 0.05), (0.02, 0.10, 0.05), (0.01, 0.20, 0.02)]:
        cnt = (mat_q12[:, w_est] > 0).sum(axis=0).astype(np.float64)
        gam = cnt / (cnt + 8.0)
        u_opt, w_opt, dv_opt = train_cosine_lbfgs(
            u_b, v_w, sf_06[w_est], mat_q12[:, w_est], mat_new_12[:, w_est], gam,
            reg_u=reg_u, reg_w=reg_w, reg_dv=reg_dv, maxiter=120
        )
        vc_opt = sf_06 @ w_opt
        v_opt = vc_opt.copy()
        v_opt[w_est] = vc_opt[w_est] + gam[:, None] * dv_opt
        uf, vf = apply_ipo_circle(u_opt, v_opt, ipo25_mask, pz06, r=0.72, beta=0.72)
        cm = cosine_matrix(uf, vf)
        t12 = eval_test1_and_test2(cm, mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)
        t324 = eval_test3(cm, mgr_ids, stk_ids, comp, fil, hold, "2025-06-30", "2025-12-31")
        print(f"  L-BFGS-B (ru={reg_u},rw={reg_w},rdv={reg_dv}) | T1={t12['test1_auc']:.4f} T2={t12['test2_score']:.4f} T3(2->4)={t324['test3_auc']:.4f}")

    oof_lb = eval_5fold_ipo25(docs_06, embs, mf_prod, comp, fil, hold, avail[:2], r_circle=0.72, use_lbfgs=True)
    print(f"  L-BFGS-B 5fold-OOF | T1={oof_lb['oof_t1']:.4f} T2={oof_lb['oof_t2']:.4f}")


if __name__ == "__main__":
    main()
