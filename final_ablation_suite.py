"""Final multi-split ablation, architecture selection, and dimensionality study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.utils.extmath import randomized_svd, svd_flip

from evaluate_backtest import (
    cosine_matrix,
    eval_coldstart_established_t12,
    eval_test1_and_test2,
    eval_test3,
    load_clean_data,
)
from run_experiments import apply_ipo_circle, build_holdings_matrix, build_stock_features


def row_norm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x / n, n


def refine_warm_bpr(
    u_init: np.ndarray,
    v_init: np.ndarray,
    h_warm: np.ndarray,
    new_mat: np.ndarray | None,
    pop_groups: list[np.ndarray],
    tau: float = 6.0,
    w_new: float = 0.5,
    reg_u: float = 0.01,
    reg_v: float = 0.005,
    maxiter: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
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
            if new_mat is not None:
                nw_g = (new_mat[:, grp] > 0).astype(np.float64)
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


def apply_15d_1d(u_style: np.ndarray, v_style: np.ndarray, cold_mask: np.ndarray, prop_z: np.ndarray, a_max: float = 0.25, beta: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    u_u, _ = row_norm(u_style)
    v_u, _ = row_norm(v_style)
    alpha = a_max * np.tanh(prop_z)
    u_out = np.hstack([np.sqrt(np.maximum(1.0 - alpha ** 2, 0.0))[:, None] * u_u, alpha[:, None]])
    v_out = np.hstack([v_u, np.zeros((len(v_u), 1), dtype=np.float64)])
    v_out[cold_mask, :-1] = np.sqrt(1.0 - beta ** 2) * v_u[cold_mask]
    v_out[cold_mask, -1] = beta
    return u_out, v_out


def compute_prop_z(mf_df: pd.DataFrame, ipo_train_cnt: np.ndarray | None = None, include_top197: bool = True) -> np.ndarray:
    df = mf_df.sort_values("manager_id").reset_index(drop=True)
    cols = ["log_ipo_24_25_cnt", "ipo_24_25_weight", "turnover", "adr_weight"]
    weights = [1.0, 0.5, 0.5, 0.3]
    z_sum = np.zeros(len(df), dtype=np.float64)
    for col, w in zip(cols, weights):
        vals = df[col].to_numpy(dtype=np.float64)
        z_sum += w * (vals - vals.mean()) / max(vals.std(), 1e-9)
    if include_top197:
        t_val = 1.0 - df["top197_ratio"].to_numpy(dtype=np.float64)
        z_sum += 0.4 * (t_val - t_val.mean()) / max(t_val.std(), 1e-9)
    if ipo_train_cnt is not None:
        lv = np.log1p(ipo_train_cnt)
        z_sum += 1.0 * (lv - lv.mean()) / max(lv.std(), 1e-9)
    z_sum -= z_sum.mean()
    z_sum /= max(z_sum.std(), 1e-9)
    return z_sum


def fit_style_model(
    hold_sub: pd.DataFrame,
    new_sub: pd.DataFrame | None,
    sf: np.ndarray,
    mf_df: pd.DataFrame,
    mgr_ids: list[str],
    stk_ids: list[str],
    warm_mask: np.ndarray,
    style_dim: int,
    cw: float = 1.0,
    mapper: str = "pls",
    pls_c: int = 10,
    bpr_weight: float = 0.0,
    reg_uv: float = 0.01,
    shrink_k: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    w_idx = np.where(warm_mask)[0]
    m_full = build_holdings_matrix(hold_sub, mgr_ids, stk_ids, q_decay=0.85)
    hw = m_full[:, w_idx]
    cmat = mf_df.sort_values("manager_id")[[f"cusip_svd_{k}" for k in range(24)]].to_numpy(dtype=np.float64)
    sc = np.linalg.norm(hw) / max(np.linalg.norm(cmat), 1e-12)
    jmat = np.hstack([hw, cw * sc * cmat]) if cw > 0 else hw
    u, s, vt = randomized_svd(jmat, n_components=style_dim, random_state=42)
    u, vt = svd_flip(u, vt)
    u_svd = u * np.sqrt(s)[None, :]
    vw_svd = vt[:, : len(w_idx)].T * np.sqrt(s)[None, :]

    if bpr_weight > 0.0:
        m_new = build_holdings_matrix(new_sub, mgr_ids, stk_ids, q_decay=1.0)[:, w_idx] if new_sub is not None else None
        pop_w = (hw > 0).sum(axis=0)
        pop_ord = np.argsort(pop_w, kind="mergesort")
        pop_groups = [arr for arr in np.array_split(pop_ord, 4)]
        u_bpr, vw_bpr = refine_warm_bpr(u_svd, vw_svd, hw, m_new, pop_groups, tau=6.0, w_new=0.5, reg_u=reg_uv, reg_v=reg_uv * 0.5)
        u_base = (1.0 - bpr_weight) * u_svd + bpr_weight * u_bpr
        vw_base = (1.0 - bpr_weight) * vw_svd + bpr_weight * vw_bpr
    else:
        u_base, vw_base = u_svd, vw_svd

    if mapper == "pls":
        nc = min(pls_c, style_dim, len(w_idx) - 1, sf.shape[1])
        v_c = PLSRegression(n_components=nc).fit(sf[w_idx], vw_base).predict(sf)
    elif mapper == "ridge":
        v_c = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(sf[w_idx], vw_base).predict(sf)
    elif mapper == "blend":
        nc = min(pls_c, style_dim, len(w_idx) - 1, sf.shape[1])
        vp = PLSRegression(n_components=nc).fit(sf[w_idx], vw_base).predict(sf)
        vr = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(sf[w_idx], vw_base).predict(sf)
        v_c = 0.7 * vp + 0.3 * vr
    else:
        # Random content fallback for holdings-only baseline
        rng = np.random.default_rng(42)
        v_c = rng.normal(0.0, 0.01, size=(len(stk_ids), style_dim))

    cnt = (hw > 0).sum(axis=0).astype(np.float64)
    gam = cnt / (cnt + shrink_k)
    v_all = v_c.copy()
    v_all[w_idx] = gam[:, None] * vw_base + (1.0 - gam)[:, None] * v_c[w_idx]
    return u_base, v_all


def eval_config(
    label: str,
    comp: pd.DataFrame,
    mgr: pd.DataFrame,
    fil: pd.DataFrame,
    hold: pd.DataFrame,
    docs: pd.DataFrame,
    embs: pd.DataFrame,
    mfeats: pd.DataFrame,
    emb_keys: list[str],
    pca_dim: int = 32,
    cw: float = 1.0,
    mapper: str = "pls",
    bpr_w: float = 0.5,
    reg_uv: float = 0.01,
    d_total: int = 16,
    geo: str = "circle",
    r_circ: float = 0.78,
    use_top197: bool = True,
    use_ipo_train_prop: bool = True,
) -> dict[str, float]:
    mgr_ids = sorted(mgr["manager_id"].tolist())
    stk_ids = sorted(comp["stock_id"].tolist())
    comp_s = comp.sort_values("stock_id").reset_index(drop=True)
    est_mask = (comp_s["status"] == "established").to_numpy()
    ipo25_mask = (comp_s["status"] == "ipo_2025H2").to_numpy()
    ipo25_idx = np.where(ipo25_mask)[0]
    ipo25_ids = comp[comp["status"] == "ipo_2025H2"]["stock_id"].tolist()

    h_q12 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30"]) & (hold["filing_date"] <= "2025-08-29")]
    h_q1 = hold[(hold["quarter_end"] == "2025-03-31") & (hold["filing_date"] <= "2025-08-29")]
    h_q2 = hold[(hold["quarter_end"] == "2025-06-30") & (hold["filing_date"] <= "2025-08-29")]
    new_q2 = h_q2.merge(h_q1[["manager_id", "stock_id"]].drop_duplicates(), on=["manager_id", "stock_id"], how="left", indicator=True)
    new_q2 = new_q2[new_q2["_merge"] == "left_only"]

    h_q123 = hold[hold["quarter_end"].isin(["2025-03-31", "2025-06-30", "2025-09-30"]) & (hold["filing_date"] <= "2025-11-20")]
    h_q3 = hold[(hold["quarter_end"] == "2025-09-30") & (hold["filing_date"] <= "2025-11-20")]
    new_q3 = h_q3.merge(h_q12[["manager_id", "stock_id"]].drop_duplicates(), on=["manager_id", "stock_id"], how="left", indicator=True)
    new_q3 = new_q3[new_q3["_merge"] == "left_only"]

    h_q4 = hold[hold["quarter_end"] == "2025-12-31"]
    new_q4 = h_q4.merge(h_q123[["manager_id", "stock_id"]].drop_duplicates(), on=["manager_id", "stock_id"], how="left", indicator=True)
    new_q4 = new_q4[new_q4["_merge"] == "left_only"]

    docs_06 = docs[docs["snapshot"] == "bt06"].sort_values("stock_id").reset_index(drop=True)
    mf_06 = mfeats[mfeats["snapshot"] == "bt06"].sort_values("manager_id").reset_index(drop=True)
    docs_11 = docs[docs["snapshot"] == "bt11"].sort_values("stock_id").reset_index(drop=True)
    mf_11 = mfeats[mfeats["snapshot"] == "bt11"].sort_values("manager_id").reset_index(drop=True)
    mf_prod = mfeats[mfeats["snapshot"] == "prod"].sort_values("manager_id").reset_index(drop=True)

    sdim = d_total - 2 if geo == "circle" else (d_total - 1 if geo == "amp15" else d_total)

    def build_geo(u_st: np.ndarray, v_st: np.ndarray, cold_m: np.ndarray, pz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if geo == "circle":
            u_u, _ = row_norm(u_st)
            v_u, _ = row_norm(v_st)
            cos_t = np.tanh(pz)
            sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))
            uf = np.hstack([np.sqrt(1.0 - r_circ ** 2) * u_u, (r_circ * cos_t)[:, None], (r_circ * sin_t)[:, None]])
            vf = np.zeros((len(v_u), d_total), dtype=np.float64)
            vf[:, :sdim] = v_u
            vf[cold_m, :sdim] = np.sqrt(1.0 - r_circ ** 2) * v_u[cold_m]
            vf[cold_m, sdim] = r_circ
            return uf, vf
        if geo == "amp15":
            return apply_15d_1d(u_st, v_st, cold_m, pz, a_max=0.25, beta=0.85)
        return u_st, v_st

    # Split A: bt06
    sf06 = build_stock_features(docs_06, embs, emb_keys, est_mask, pca_dim=pca_dim)
    u06, v06 = fit_style_model(h_q12, new_q2, sf06, mf_06, mgr_ids, stk_ids, est_mask, sdim, cw=cw, mapper=mapper, bpr_weight=bpr_w, reg_uv=reg_uv)
    pz06 = compute_prop_z(mf_06, include_top197=use_top197)
    uf06, vf06 = build_geo(u06, v06, ipo25_mask, pz06)
    cm06 = cosine_matrix(uf06, vf06)
    t12 = eval_test1_and_test2(cm06, mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)
    t324 = eval_test3(cm06, mgr_ids, stk_ids, comp, fil, hold, "2025-06-30", "2025-12-31")

    # Split B: bt11 Q3->Q4
    w3_m = build_holdings_matrix(h_q123, mgr_ids, stk_ids).sum(axis=0) > 0
    sf11 = build_stock_features(docs_11, embs, emb_keys, w3_m, pca_dim=pca_dim)
    u11, v11 = fit_style_model(h_q123, new_q3, sf11, mf_11, mgr_ids, stk_ids, w3_m, sdim, cw=cw, mapper=mapper, bpr_weight=bpr_w, reg_uv=reg_uv)
    pz11 = compute_prop_z(mf_11, include_top197=use_top197)
    uf11, vf11 = build_geo(u11, v11, np.zeros(len(stk_ids), dtype=bool), pz11)
    t334 = eval_test3(cosine_matrix(uf11, vf11), mgr_ids, stk_ids, comp, fil, hold, "2025-09-30", "2025-12-31")

    # Split C: 5-fold ipo25 OOF
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    m_full = build_holdings_matrix(hold, mgr_ids, stk_ids)
    oof_v = np.zeros((len(stk_ids), d_total))
    oof_us = []
    for tr, va in kf.split(ipo25_idx):
        tr_s = ipo25_idx[tr]
        va_s = ipo25_idx[va]
        tr_m = est_mask.copy()
        tr_m[tr_s] = True
        warm_m = tr_m & (m_full.sum(axis=0) > 0)
        sf_k = build_stock_features(docs_06, embs, emb_keys, warm_m, pca_dim=pca_dim)
        tr_sids = [stk_ids[j] for j in np.where(warm_m)[0]]
        uk, vk = fit_style_model(hold[hold["stock_id"].isin(tr_sids)], new_q4, sf_k, mf_prod, mgr_ids, stk_ids, warm_m, sdim, cw=cw, mapper=mapper, bpr_weight=bpr_w, reg_uv=reg_uv)
        tr_ipo_sids = [stk_ids[j] for j in tr_s]
        if use_ipo_train_prop:
            cnt_tr = hold[hold["stock_id"].isin(tr_ipo_sids)].groupby("manager_id")["stock_id"].nunique()
            tr_cnt_arr = np.array([float(cnt_tr.get(m, 0.0)) for m in mgr_ids])
        else:
            tr_cnt_arr = None
        pz_k = compute_prop_z(mf_prod, ipo_train_cnt=tr_cnt_arr, include_top197=use_top197)
        cold_f = np.zeros(len(stk_ids), dtype=bool)
        cold_f[va_s] = True
        ufk, vfk = build_geo(uk, vk, cold_f, pz_k)
        oof_v[va_s] = vfk[va_s]
        oof_us.append(ufk)
    oof_res = eval_test1_and_test2(cosine_matrix(np.mean(oof_us, axis=0), oof_v), mgr_ids, stk_ids, comp, fil, hold, ipo25_ids)

    # Split D: 5-fold established cold-start
    est_idx = np.where(est_mask)[0]
    et2 = []
    for tr, va in kf.split(est_idx):
        tr_m = np.zeros(len(stk_ids), dtype=bool)
        tr_m[est_idx[tr]] = True
        sf_e = build_stock_features(docs_06, embs, emb_keys, tr_m, pca_dim=pca_dim)
        tr_sids = [stk_ids[j] for j in est_idx[tr]]
        ue, ve = fit_style_model(h_q12[h_q12["stock_id"].isin(tr_sids)], new_q2, sf_e, mf_06, mgr_ids, stk_ids, tr_m, sdim, cw=cw, mapper=mapper, bpr_weight=bpr_w, reg_uv=reg_uv)
        re_s = eval_coldstart_established_t12(cosine_matrix(ue, ve), mgr_ids, stk_ids, fil, hold, [stk_ids[j] for j in est_idx[va]], "2025-06-30")
        et2.append(re_s["est_t2"])

    out = {
        "t1": t12["test1_auc"],
        "t2": t12["test2_score"],
        "t3_24": t324["test3_auc"],
        "t3_34": t334["test3_auc"],
        "oof_t1": oof_res["test1_auc"],
        "oof_t2": oof_res["test2_score"],
        "est_t2": float(np.mean(et2)),
    }
    mean_bt = float(np.mean([out["t1"], out["t2"], out["t3_24"]]))
    print(
        f"{label:34s} | bt06 T1={out['t1']:.4f} T2={out['t2']:.4f} T3(24)={out['t3_24']:.4f} "
        f"T3(34)={out['t3_34']:.4f} | OOF T1={out['oof_t1']:.4f} T2={out['oof_t2']:.4f} | EstT2={out['est_t2']:.4f} | Mean={mean_bt:.4f}",
        flush=True,
    )
    return out


def main() -> None:
    comp, mgr, fil, hold = load_clean_data("data")
    docs = pd.read_parquet("cache/parsed_company_docs.parquet")
    embs = pd.read_parquet("cache/doc_embeddings.parquet")
    mfeats = pd.read_parquet("cache/manager_features.parquet")

    print("=== Part 1: Approved HF Encoder Comparison (d=16, cw=1.0, PLS, bpr=0.5) ===", flush=True)
    for ekeys in [["bge_base"], ["gte_base"], ["e5_large"], ["bge_base", "e5_large"], ["bge_base", "gte_base"], ["bge_base", "gte_base", "e5_large"]]:
        eval_config("+".join(ekeys), comp, mgr, fil, hold, docs, embs, mfeats, ekeys, cw=1.0, mapper="pls", bpr_w=0.5, d_total=16, geo="circle", r_circ=0.78)

    print("\n=== Part 2: Architecture, BPR Blend & Geometry Ablation (bge+gte+e5) ===", flush=True)
    ek_all = ["bge_base", "gte_base", "e5_large"]
    eval_config("Holdings only (cw=0, no content)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=0.0, mapper="none", bpr_w=0.0, d_total=16, geo="none")
    eval_config("SVD+Ridge (cw=0.0, no 13F)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=0.0, mapper="ridge", bpr_w=0.0, d_total=16, geo="circle")
    eval_config("SVD+PLS (cw=0.0, no 13F)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=0.0, mapper="pls", bpr_w=0.0, d_total=16, geo="circle")
    eval_config("SVD+PLS (cw=0.8, no BPR)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=0.8, mapper="pls", bpr_w=0.0, d_total=16, geo="circle")
    eval_config("SVD+PLS (cw=1.0, no BPR)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=0.0, d_total=16, geo="circle")
    eval_config("BPR(0.5)+PLS (cw=0.8)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=0.8, mapper="pls", bpr_w=0.5, d_total=16, geo="circle")
    eval_config("BPR(0.5)+PLS (cw=1.0)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=0.5, d_total=16, geo="circle")
    eval_config("BPR(1.0)+PLS (cw=1.0)", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=1.0, d_total=16, geo="circle")
    eval_config("BPR(0.5)+Blend(PLS+Ridge) cw=1.0", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="blend", bpr_w=0.5, d_total=16, geo="circle")
    eval_config("BPR(0.5)+PLS 15D+1D amp15", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=0.5, d_total=16, geo="amp15")
    eval_config("BPR(0.5)+PLS 16D no circle", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=0.5, d_total=16, geo="none")

    print("\n=== Part 3: Dimensionality Sweep (d = 4, 8, 12, 16, 24, 32) ===", flush=True)
    for d_tot in [4, 8, 12, 16, 24, 32]:
        eval_config(f"BPR(0.5)+PLS d={d_tot}", comp, mgr, fil, hold, docs, embs, mfeats, ek_all, cw=1.0, mapper="pls", bpr_w=0.5, d_total=d_tot, geo="circle")


if __name__ == "__main__":
    main()

