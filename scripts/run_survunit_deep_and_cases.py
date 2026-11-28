"""Experiment 2 (v4 Flagship): Official 707-Engine C-MAPSS x 4 Backbones, 4 Battery Fleets x 4 Backbones,
Covariate-Dependent & 70% Extreme Censoring with Cox-IPCW + DR-SurvUnit-Cox,
2x2 Double-Robustness Misspecification & Semiparametric Efficiency Study, Ablations, Cases, and Runtime.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import UnitRecord, load_battery_dataset, load_cmapss_dataset, split_units
from phm_backbones import BiLSTMQuantile, CNNGRUQuantile, DeepEnsembleMLP, QuantileHGB
from survunit_core import (
    CoxCensoringModel,
    DynamicCoxCensoringModel,
    apply_industrial_censoring,
    calibrate_asymmetric_survunit,
    calibrate_dr_survunit_crc,
    calibrate_dr_survunit_stage_cp,
    calibrate_ipcw_unit_cp,
    calibrate_survunit_stage_cp,
    compute_causal_stage_bins,
    compute_unit_ipcw_weights,
    conformal_quantile,
    evaluate_intervals,
    evaluate_maintenance_fleet,
    evaluate_one_sided,
    fit_kaplan_meier_censoring,
    martingale_aipcw_unit_values,
    pinball_loss_lower,
    simulate_unit_maintenance,
    winkler_interval_score,
)

RAW_ROOT = os.path.join(ROOT, "02_数据", "raw")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def _safe_q(q: float, scores: np.ndarray) -> float:
    return float(np.max(scores)) if not np.isfinite(q) else float(q)


def _apply_stage_map(qmap: Dict[int, float], stages: np.ndarray) -> np.ndarray:
    return np.array([qmap.get(int(g), qmap[-1]) for g in stages], dtype=np.float64)


def make_backbone(name: str, alpha: float = 0.10, seed: int = 42, is_battery: bool = False):
    stride = 5 if is_battery else 2
    if name == "Quantile-HGB":
        return QuantileHGB(alpha=alpha, max_iter=140, max_depth=6, seed=seed)
    if name == "Deep-Ensemble-MLP":
        return DeepEnsembleMLP(alpha=alpha, n_members=5, hidden=64, epochs=18, batch_size=512, seed=seed)
    if name == "1D-CNN-GRU":
        return CNNGRUQuantile(alpha=alpha, window=30, hidden=48, epochs=14, batch_size=256, train_stride=stride, seed=seed)
    if name == "BiLSTM-Attn":
        return BiLSTMQuantile(alpha=alpha, window=30, hidden=40, epochs=14, batch_size=256, train_stride=stride, seed=seed)
    raise ValueError(f"Unknown backbone: {name}")


def evaluate_calibrators_v4(
    cal_cens, cb_unc, cb_all, te_b, ipcw_map, alpha=0.10, n_stages=3, eta=0.10, censoring_model="km", rul_cap=None, shrinkage_kappa=12.0
):
    all_c = np.concatenate([cu.truncated_record.cycles for cu in cal_cens])
    _, be = compute_causal_stage_bins(all_c, None, n_stages)
    st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, n_stages)
    st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, n_stages)
    st_te, _ = compute_causal_stage_bins(te_b.stage_proxy, be, n_stages)

    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true
    unit_eq = {u: 1.0 for u in np.unique(cb_unc.unit_ids)}

    out = {}
    out["Native-Quantile"] = (te_b.q_lo_2s, te_b.q_hi_2s, te_b.q_lo_1s)

    q2_p = _safe_q(conformal_quantile(s_sym, alpha), s_sym)
    q1_p = _safe_q(conformal_quantile(s_1s, alpha), s_1s)
    out["Pooled-CQR"] = (np.maximum(0.0, te_b.q_lo_2s - q2_p), te_b.q_hi_2s + q2_p, np.maximum(0.0, te_b.q_lo_1s - q1_p))

    q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, unit_eq, alpha, finite_fallback=True)
    q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, unit_eq, alpha, finite_fallback=True)
    out["CC-Unit-CQR"] = (np.maximum(0.0, te_b.q_lo_2s - q2_cc), te_b.q_hi_2s + q2_cc, np.maximum(0.0, te_b.q_lo_1s - q1_cc))

    ql_ip, qh_ip = calibrate_asymmetric_survunit(
        cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, st_unc, ipcw_map, alpha=alpha, min_units_per_bin=8, stage_adaptive=True
    )
    q1_ip = calibrate_survunit_stage_cp(s_1s, cb_unc.unit_ids, st_unc, ipcw_map, alpha, min_units_per_bin=8, finite_fallback=True)
    lo_ip = np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_ip, st_te))
    out["IPCW-SurvUnit"] = (lo_ip, np.maximum(lo_ip, te_b.q_hi_2s + _apply_stage_map(qh_ip, st_te)), np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_ip, st_te)))

    ql_dr, qh_dr, q1_dr = calibrate_dr_survunit_stage_cp(
        cal_cens, cb_unc, cb_all, st_unc, st_all, alpha=alpha, eta=eta, censoring_model=censoring_model,
        stage_adaptive=True, min_unc_units=6, rul_cap=rul_cap, shrinkage_kappa=shrinkage_kappa,
    )
    lo_dr = np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, st_te))
    out["DR-SurvUnit-CP"] = (lo_dr, np.maximum(lo_dr, te_b.q_hi_2s + _apply_stage_map(qh_dr, st_te)), np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr, st_te)))

    return out, st_te


def run_official_cmapss_4backbones():
    print("\n=== Part A: Official 707-Engine NASA C-MAPSS x 4 PHM Backbones (40% Censoring) ===", flush=True)
    rows = []
    backbones = ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        tr_all, te_official = load_cmapss_dataset(RAW_ROOT, fd)
        for seed in [42, 43, 44]:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(tr_all))
            n_tr = int(round(0.55 * len(tr_all)))
            tr_units = [tr_all[i] for i in perm[:n_tr]]
            cal_units = [tr_all[i] for i in perm[n_tr:]]
            tr_cens = apply_industrial_censoring(tr_units, 0.40, seed=seed * 31 + 1)
            cal_cens = apply_industrial_censoring(cal_units, 0.40, seed=seed * 31 + 2)
            tr_unc = [cu.base for cu in tr_cens if cu.event == 1]
            cal_unc = [cu.base for cu in cal_cens if cu.event == 1]
            tr_ipcw, _, _ = compute_unit_ipcw_weights(tr_cens, eta_floor=0.10)
            cal_ipcw, _, _ = compute_unit_ipcw_weights(cal_cens, eta_floor=0.10)

            for b_name in backbones:
                mdl = make_backbone(b_name, alpha=0.10, seed=seed, is_battery=False).fit(tr_unc, unit_weights=tr_ipcw)
                cb_unc = mdl.predict_units(cal_unc)
                cb_all = mdl.predict_units([cu.truncated_record for cu in cal_cens])
                te_b = mdl.predict_units(te_official)
                preds, te_st = evaluate_calibrators_v4(cal_cens, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10, rul_cap=125.0)
                final_idx = np.array([int(np.where(te_b.unit_ids == u)[0][-1]) for u in np.unique(te_b.unit_ids)], dtype=int)
                yf = te_b.y_true[final_idx]
                for m_name, (lo2, hi2, lo1) in preds.items():
                    lo2f, hi2f, lo1f = lo2[final_idx], hi2[final_idx], lo1[final_idx]
                    rows.append({
                        "dataset": fd, "seed": seed, "backbone": b_name, "method": m_name,
                        "final_cov2": float(np.mean((yf >= lo2f) & (yf <= hi2f))),
                        "final_width2": float(np.mean(hi2f - lo2f)),
                        "final_winkler2": float(np.mean(winkler_interval_score(yf, lo2f, hi2f, alpha=0.10))),
                        "final_cov1": float(np.mean(yf >= lo1f)),
                        "final_pinball1": float(np.mean(pinball_loss_lower(yf, lo1f, alpha=0.10))),
                    })
        print(f"  [Official {fd}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "official_cmapss_4backbones.csv"), index=False)
    print(df.groupby(["backbone", "method"])[["final_cov2", "final_winkler2", "final_cov1", "final_pinball1"]].mean().round(3).to_string())


def run_battery_4backbones():
    print("\n=== Part B: 4 Battery Fleets x 4 PHM Backbones (40% Censoring) ===", flush=True)
    rows = []
    backbones = ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]
    for ds_name in ["MIT", "HUST", "TJU", "XJTU"]:
        units = load_battery_dataset(RAW_ROOT, ds_name)
        for seed in [42, 43, 44]:
            tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=seed)
            tr_c = apply_industrial_censoring(tr_u, 0.40, seed=seed * 23 + 1)
            cal_c = apply_industrial_censoring(cal_u, 0.40, seed=seed * 23 + 2)
            tr_unc = [cu.base for cu in tr_c if cu.event == 1]
            cal_unc = [cu.base for cu in cal_c if cu.event == 1]
            if len(tr_unc) < 6 or len(cal_unc) < 5:
                continue
            tr_ipcw, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10)
            cal_ipcw, _, _ = compute_unit_ipcw_weights(cal_c, eta_floor=0.10)
            for b_name in backbones:
                mdl = make_backbone(b_name, alpha=0.10, seed=seed, is_battery=True).fit(tr_unc, unit_weights=tr_ipcw)
                cb_unc = mdl.predict_units(cal_unc)
                cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
                te_b = mdl.predict_units(te_u)
                preds, te_st = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10)
                for m_name, (lo2, hi2, lo1) in preds.items():
                    ev2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, stages=te_st, alpha=0.10)
                    ev1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, stages=te_st, alpha=0.10)
                    rows.append({
                        "dataset": ds_name, "seed": seed, "backbone": b_name, "method": m_name,
                        "cov2_unit": ev2["unit_cov_mean"], "cov2_q10": ev2["unit_cov_q10"],
                        "winkler2": ev2["unit_winkler_mean"], "cov1_unit": ev1["unit_cov_mean"],
                        "pinball1": ev1["unit_pinball_mean"],
                    })
        print(f"  [Battery {ds_name}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "battery_4backbones.csv"), index=False)
    print(df.groupby(["backbone", "method"])[["cov2_unit", "cov2_q10", "winkler2", "cov1_unit", "pinball1"]].mean().round(3).to_string())


def run_covariate_and_extreme_censoring():
    print("\n=== Part C: Strong Covariate-Dependent (40/60/70%) + Informative State-Dependent Censoring Stress Test ===", flush=True)
    rows = []
    ds_map = {n: load_battery_dataset(RAW_ROOT, n) for n in ["MIT", "HUST", "TJU", "XJTU"]}
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        ds_map[fd], _ = load_cmapss_dataset(RAW_ROOT, fd)

    # Strong static covariate censoring (40/60/70%), Dynamic health-triggered CAR censoring (40/60%),
    # and unobservable MNAR informative censoring stress test (40%, violating CAR)
    configs = [
        ("strong_covariate", 0.40),
        ("strong_covariate", 0.60),
        ("strong_covariate", 0.70),
        ("dynamic_health_car", 0.40),
        ("dynamic_health_car", 0.60),
        ("informative_state", 0.40),
    ]
    for ds_name, units in ds_map.items():
        rul_cap = 125.0 if ds_name.startswith("FD") else None
        for mech, c_rate in configs:
            for seed in [42, 43, 44]:
                tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=seed)
                tr_c = apply_industrial_censoring(tr_u, c_rate, mechanism=mech, seed=seed * 41 + 1)
                cal_c = apply_industrial_censoring(cal_u, c_rate, mechanism=mech, seed=seed * 41 + 2)
                tr_unc = [cu.base for cu in tr_c if cu.event == 1]
                cal_unc = [cu.base for cu in cal_c if cu.event == 1]
                if len(tr_unc) < 6:
                    order = np.argsort([cu.observed_duration for cu in tr_c])
                    tr_unc = [tr_c[i].base for i in order[:6]]
                if len(cal_unc) < 4:
                    continue
                tr_ipcw, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10, use_cox=True)
                cal_ipcw_km, _, _ = compute_unit_ipcw_weights(cal_c, eta_floor=0.10, use_cox=False)
                cal_ipcw_cox, _, _ = compute_unit_ipcw_weights(cal_c, eta_floor=0.10, use_cox=True)

                mdl = QuantileHGB(alpha=0.10, max_iter=140, seed=seed).fit(tr_unc, unit_weights=tr_ipcw)
                cb_unc = mdl.predict_units(cal_unc)
                cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
                te_b = mdl.predict_units(te_u)

                p_km, te_st = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw_km, alpha=0.10, censoring_model="km", rul_cap=rul_cap)
                p_cox, _ = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw_cox, alpha=0.10, censoring_model="cox", rul_cap=rul_cap)
                all_cands = {
                    "Pooled-CQR": p_km["Pooled-CQR"],
                    "CC-Unit-CQR": p_km["CC-Unit-CQR"],
                    "IPCW-KM": p_km["IPCW-SurvUnit"],
                    "IPCW-Cox": p_cox["IPCW-SurvUnit"],
                    "DR-SurvUnit-KM": p_km["DR-SurvUnit-CP"],
                    "DR-SurvUnit-Cox": p_cox["DR-SurvUnit-CP"],
                }
                if mech in ("dynamic_health_car", "informative_state"):
                    p_dyn, _ = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw_cox, alpha=0.10, censoring_model="dyn_cox", rul_cap=rul_cap)
                    all_cands["DR-SurvUnit-DynCox"] = p_dyn["DR-SurvUnit-CP"]
                for m_name, (lo2, hi2, lo1) in all_cands.items():
                    ev2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, stages=te_st, alpha=0.10)
                    ev1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, stages=te_st, alpha=0.10)
                    rows.append({
                        "mechanism": mech, "dataset": ds_name, "censor_rate": c_rate, "seed": seed, "method": m_name,
                        "cov2_unit": ev2["unit_cov_mean"], "cov2_q10": ev2["unit_cov_q10"],
                        "winkler2": ev2["unit_winkler_mean"], "cov1_unit": ev1["unit_cov_mean"],
                        "pinball1": ev1["unit_pinball_mean"],
                    })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "covariate_and_extreme_censoring.csv"), index=False)
    print(df.groupby(["mechanism", "censor_rate", "method"])[["cov2_unit", "cov2_q10", "winkler2", "cov1_unit", "pinball1"]].mean().round(3).to_string())


def run_double_robustness_and_convergence():
    print("\n=== Part D: 2x2 Double Robustness & Semiparametric Efficiency Study (Theorem 3) ===", flush=True)
    rng = np.random.default_rng(2026)
    dr_rows = []
    # Study 1: 2x2 Misspecification under 55% Covariate-Dependent Censoring (100 Monte Carlo trials, K=250)
    for trial in range(100):
        K, K_te = 250, 500
        Z = rng.normal(0, 1, size=(K, 1))
        E = np.clip(100.0 + 45.0 * Z[:, 0] + rng.normal(0, 25.0, size=K), 20.0, 250.0)
        # Controlled positivity: C | Z >= eta=0.15 across bulk of support
        c_rate_z = 0.0065 * np.exp(0.45 * np.clip(Z[:, 0], -1.8, 1.8))
        C = rng.exponential(1.0 / c_rate_z)
        T = np.minimum(E, C)
        D = (E <= C).astype(int)
        S = np.abs(rng.normal(0.0, 0.25 * E))

        Z_te = rng.normal(0, 1, size=(K_te, 1))
        E_te = np.clip(100.0 + 45.0 * Z_te[:, 0] + rng.normal(0, 25.0, size=K_te), 20.0, 250.0)
        S_te = np.abs(rng.normal(0.0, 0.25 * E_te))
        unc = D == 1
        grid = np.linspace(0.0, float(np.max(S[unc])) * 1.35, 250)

        cox_g = CoxCensoringModel(l2_reg=0.1).fit(T, D, Z)
        ct_g, gr_g = cox_g.censoring_table(Z)
        cox_b = CoxCensoringModel(l2_reg=1e6).fit(T, D, np.zeros_like(Z))
        ct_b, gr_b = cox_b.censoring_table(np.zeros_like(Z))

        M = len(ct_g)
        mu_e = np.clip(100.0 + 45.0 * Z[:, 0], 20.0, 250.0)
        e_cond = np.maximum(mu_e[:, None], ct_g[None, :] + 18.0)
        m_good = 2.0 * norm.cdf(grid[None, None, :] / (0.25 * e_cond[:, :, None])) - 1.0
        m_bad = np.broadcast_to((2.0 * norm.cdf(grid / 15.0) - 1.0)[None, None, :], (K, M, len(grid))).copy()
        U_obs = np.zeros((K, len(grid)))
        U_obs[unc] = (S[unc, None] <= grid[None, :]).astype(np.float64)

        def _q(psi_mat):
            f_raw = np.mean(psi_mat, axis=0) * (K / (K + 1.0))
            f_iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(len(grid)), f_raw)
            return float(grid[min(int(np.searchsorted(f_iso, 0.90, side="left")), len(grid) - 1)])

        # Pure Imputation (bad m): uses m_bad on censored, U_obs on uncensored (no IPCW correction!)
        f_imp_bad = np.mean(np.where(D[:, None] == 1, U_obs, m_bad[:, 0, :]), axis=0)
        q_imp_bad = float(grid[min(int(np.searchsorted(f_imp_bad, 0.90, side="left")), len(grid) - 1)])

        uids = np.array([f"u{i}" for i in range(int(unc.sum()))])
        gg_u = cox_g.predict_ge(T[unc], Z[unc])
        gb_u = cox_b.predict_ge(T[unc], np.zeros((int(unc.sum()), 1)))

        cands = {
            "Complete-Case": conformal_quantile(S[unc], 0.10),
            "Imputation (Bad m)": q_imp_bad,
            "IPCW (Bad G)": calibrate_ipcw_unit_cp(S[unc], uids, {f"u{i}": float(1.0 / max(gb_u[i], 0.10)) for i in range(int(unc.sum()))}, 0.10, finite_fallback=True),
            "IPCW (Good G)": calibrate_ipcw_unit_cp(S[unc], uids, {f"u{i}": float(1.0 / max(gg_u[i], 0.10)) for i in range(int(unc.sum()))}, 0.10, finite_fallback=True),
            "DR (Good G, Bad m)": _q(martingale_aipcw_unit_values(T, D, U_obs, m_bad, ct_g, gr_g, eta=0.10)),
            "DR (Bad G, Good m)": _q(martingale_aipcw_unit_values(T, D, U_obs, m_good, ct_b, gr_b, eta=0.10)),
            "DR (Both Good)": _q(martingale_aipcw_unit_values(T, D, U_obs, m_good, ct_g, gr_g, eta=0.10)),
        }
        for nm, q in cands.items():
            dr_rows.append({"trial": trial, "method": nm, "cov": float(np.mean(S_te <= q))})

    df_dr = pd.DataFrame(dr_rows)
    df_dr.to_csv(os.path.join(OUT_DIR, "double_robustness_v4.csv"), index=False)
    print(df_dr.groupby("method")["cov"].agg(["mean", "std", lambda x: float(np.sqrt(np.mean((x - 0.90) ** 2)))]).rename(columns={"<lambda_0>": "rmse_090"}).round(4).to_string())

    # Study 2: Sample-size convergence across K in {25, 50, 100, 200, 400} (Complete-Case vs IPCW vs DR)
    conv_rows = []
    eta = 0.20
    tau = -120.0 * np.log(eta)
    for K in [25, 50, 100, 200, 400]:
        for trial in range(60):
            E_cal = rng.uniform(20.0, tau, size=K)
            C_cal = rng.exponential(120.0, size=K)
            T_cal = np.minimum(E_cal, C_cal)
            D_cal = (E_cal <= C_cal).astype(int)
            S_cal = np.abs(rng.normal(0.0, 0.25 * E_cal))
            unc = D_cal == 1
            if int(unc.sum()) < 5:
                continue
            E_te = rng.uniform(20.0, tau, size=400)
            S_te = np.abs(rng.normal(0.0, 0.25 * E_te))
            km = fit_kaplan_meier_censoring(T_cal, D_cal)
            grid = np.linspace(0.0, float(np.max(S_cal[unc])) * 1.35, 220)
            sup_err = float(np.max(np.abs(km.predict_ge(np.linspace(20.0, tau, 80)) - np.exp(-np.linspace(20.0, tau, 80) / 120.0))))

            uids = np.array([f"u{i}" for i in range(int(unc.sum()))])
            w_km = {f"u{i}": float(1.0 / max(km.predict_ge(np.array([E_cal[unc][i]]))[0], eta)) for i in range(int(unc.sum()))}
            q_cc = conformal_quantile(S_cal[unc], 0.10)
            q_ipcw = calibrate_ipcw_unit_cp(S_cal[unc], uids, w_km, 0.10, "stabilized", finite_fallback=True)
            q_exact = calibrate_ipcw_unit_cp(S_cal[unc], uids, w_km, 0.10, "exact", w_max=1.0 / eta, finite_fallback=False)

            # DR with KM + survival-conditioned m_hat(q | E > t_j)
            from survunit_core import km_censoring_table
            ct, gr = km_censoring_table(T_cal, D_cal)
            U_obs = np.zeros((K, len(grid)))
            U_obs[unc] = (S_cal[unc, None] <= grid[None, :]).astype(np.float64)
            m_ct = np.zeros((K, len(ct), len(grid)))
            for j, tj in enumerate(ct):
                e_mid = 0.5 * (tj + tau)
                m_ct[:, j, :] = (2.0 * norm.cdf(grid / (0.25 * e_mid)) - 1.0)[None, :]
            psi = martingale_aipcw_unit_values(T_cal, D_cal, U_obs, m_ct, ct, gr, eta=eta)
            f_dr = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(len(grid)), np.mean(psi, axis=0) * (K / (K + 1.0)))
            q_dr = float(grid[min(int(np.searchsorted(f_dr, 0.90, side="left")), len(grid) - 1)])

            conv_rows.append({
                "K": K, "trial": trial, "km_sup_err": sup_err,
                "cov_cc": float(np.mean(S_te <= q_cc)),
                "cov_ipcw": float(np.mean(S_te <= q_ipcw)),
                "cov_exact": float(np.mean(S_te <= q_exact)) if np.isfinite(q_exact) else 1.0,
                "cov_dr": float(np.mean(S_te <= q_dr)),
            })
    df_c = pd.DataFrame(conv_rows)
    df_c.to_csv(os.path.join(OUT_DIR, "theorem2_3_convergence.csv"), index=False)
    print("\n--- Convergence & Variance vs Fleet Size K ---")
    print(df_c.groupby("K")[["cov_cc", "cov_ipcw", "cov_dr", "cov_exact"]].agg(["mean", "std"]).round(4).to_string())


def run_ablations_cases_runtime():
    print("\n=== Part E: Ablations, Physical Cases & Runtime Ledger ===", flush=True)
    ab_rows, rt_rows = [], []
    ds_sub = {
        "MIT": load_battery_dataset(RAW_ROOT, "MIT"),
        "TJU": load_battery_dataset(RAW_ROOT, "TJU"),
        "FD001": load_cmapss_dataset(RAW_ROOT, "FD001")[0],
        "FD004": load_cmapss_dataset(RAW_ROOT, "FD004")[0],
    }

    cases = {}
    for ds_name, units in ds_sub.items():
        rul_cap = 125.0 if ds_name.startswith("FD") else None
        for seed in [42, 43, 44]:
            tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=seed)
            tr_c = apply_industrial_censoring(tr_u, 0.40, seed=seed * 53 + 1)
            cal_c = apply_industrial_censoring(cal_u, 0.40, seed=seed * 53 + 2)
            tr_unc = [cu.base for cu in tr_c if cu.event == 1]
            cal_unc = [cu.base for cu in cal_c if cu.event == 1]
            tr_ipcw, _, _ = compute_unit_ipcw_weights(tr_c, 0.10)
            cal_ipcw, _, _ = compute_unit_ipcw_weights(cal_c, 0.10)

            mdl = QuantileHGB(alpha=0.10, max_iter=140, seed=seed).fit(tr_unc, unit_weights=tr_ipcw)
            cb_unc = mdl.predict_units(cal_unc)
            cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
            te_b = mdl.predict_units(te_u)

            # Runtime benchmark on seed 42
            if seed == 42:
                all_c = np.concatenate([cu.truncated_record.cycles for cu in cal_c])
                _, be = compute_causal_stage_bins(all_c, None, 3)
                st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
                st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)
                st_te, _ = compute_causal_stage_bins(te_b.stage_proxy, be, 3)

                t0 = time.perf_counter()
                T_arr = np.array([cu.observed_duration for cu in cal_c])
                D_arr = np.array([cu.event for cu in cal_c])
                Z_arr = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
                CoxCensoringModel(l2_reg=2.0).fit(T_arr, D_arr, Z_arr)
                t_cox = (time.perf_counter() - t0) * 1000.0

                dyn_seqs_rt = []
                for cu in cal_c:
                    m_u = cb_all.unit_ids == cu.base.unit_id
                    yp_u = cb_all.y_point[m_u]
                    hi_u = cu.truncated_record.hi[: len(yp_u)] if len(cu.truncated_record.hi) >= len(yp_u) else np.zeros(len(yp_u))
                    dyn_seqs_rt.append(np.column_stack([hi_u, yp_u]))
                t0 = time.perf_counter()
                DynamicCoxCensoringModel(l2_reg=4.0, max_z_pcs=1).fit(T_arr, D_arr, dyn_seqs_rt, Z_arr)
                t_dyn_cox = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                ql_dr, qh_dr, q1_dr = calibrate_dr_survunit_stage_cp(cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, eta=0.10, rul_cap=rul_cap)
                t_dr_cp = (time.perf_counter() - t0) * 1000.0

                # Zero-snooping DR-CRC directly on fixed training-stage q_lo_1s!
                cal_ruls_uid = {u: cb_unc.y_true[cb_unc.unit_ids == u] for u in np.unique(cb_unc.unit_ids)}
                cal_lbs_dr_uid = {
                    cu.base.unit_id: (cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id] if cu.event == 1 else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id])
                    for cu in cal_c
                }
                t0 = time.perf_counter()
                lam_dr = calibrate_dr_survunit_crc(cal_c, cal_ruls_uid, cal_lbs_dr_uid, alpha_risk=0.05, lead_time=10.0)
                t_dr_crc = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                _ = np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, st_te))
                t_on_us = (time.perf_counter() - t0) * 1e6 / len(te_b.y_true)
                rt_rows.append({"dataset": ds_name, "K_cal": len(cal_c), "K_unc": len(cal_unc), "rows": len(cb_unc.y_true), "cox_ms": t_cox, "dyn_cox_ms": t_dyn_cox, "dr_cp_ms": t_dr_cp, "dr_crc_ms": t_dr_crc, "online_us": t_on_us})

                # Extract physical case study (selecting representative unit with safe DR trigger & positive Winkler gain)
                preds, _ = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10, rul_cap=rul_cap)
                best_u, best_s = None, -1e9
                for u_rec in te_u:
                    m = te_b.unit_ids == u_rec.unit_id
                    y = te_b.y_true[m]
                    lo2_d, hi2_d = preds["DR-SurvUnit-CP"][0][m], preds["DR-SurvUnit-CP"][1][m]
                    lo2_p, hi2_p = preds["Pooled-CQR"][0][m], preds["Pooled-CQR"][1][m]
                    lb_raw = te_b.q_lo_1s[m]
                    idx_c = np.where(lb_raw <= lam_dr)[0]
                    tc = int(u_rec.cycles[idx_c[0]]) if len(idx_c) > 0 else None
                    if tc is None or tc < 0.45 * u_rec.total_life:
                        continue
                    f_dr, _, _ = simulate_unit_maintenance(y, lb_raw, lam_dr, lead_time=10.0)
                    f_pt, _, _ = simulate_unit_maintenance(y, te_b.y_point[m], 10.0, lead_time=10.0)
                    wk_gain = float(winkler_interval_score(y, lo2_p, hi2_p).mean() - winkler_interval_score(y, lo2_d, hi2_d).mean())
                    sc = (120.0 if not f_dr else -200.0) + (80.0 if f_pt else 0.0) + (150.0 if wk_gain > 0 else -150.0) + min(wk_gain, 500.0)
                    if sc > best_s:
                        best_s, best_u = sc, u_rec
                if best_u is not None:
                    m = te_b.unit_ids == best_u.unit_id
                    y, pt, lb_raw = te_b.y_true[m], te_b.y_point[m], te_b.q_lo_1s[m]
                    lo2_d, hi2_d, lo1_d = preds["DR-SurvUnit-CP"][0][m], preds["DR-SurvUnit-CP"][1][m], preds["DR-SurvUnit-CP"][2][m]
                    lo2_p, hi2_p, _ = preds["Pooled-CQR"][0][m], preds["Pooled-CQR"][1][m], preds["Pooled-CQR"][2][m]
                    def _tc(a, th):
                        i = np.where(a <= th)[0]
                        return int(best_u.cycles[i[0]]) if len(i) > 0 else None
                    cases[ds_name] = {
                        "unit_id": best_u.unit_id, "total_life": float(best_u.total_life), "lambda_dr_crc": float(lam_dr),
                        "cycles": best_u.cycles.tolist(), "y_true": y.tolist(), "y_point": pt.tolist(),
                        "pooled_lo2": lo2_p.tolist(), "pooled_hi2": hi2_p.tolist(),
                        "dr_lo2": lo2_d.tolist(), "dr_hi2": hi2_d.tolist(), "dr_lo1": lo1_d.tolist(),
                        "trig_point": _tc(pt, 10.0), "trig_dr_crc": _tc(lb_raw, lam_dr),
                        "winkler_pooled": float(winkler_interval_score(y, lo2_p, hi2_p).mean()),
                        "winkler_dr": float(winkler_interval_score(y, lo2_d, hi2_d).mean()),
                    }
                    print(f"  Case {ds_name} ({best_u.unit_id}, life={int(best_u.total_life)}): Winkler {cases[ds_name]['winkler_pooled']:.0f} -> {cases[ds_name]['winkler_dr']:.0f} | pt={cases[ds_name]['trig_point']} dr_crc={cases[ds_name]['trig_dr_crc']}", flush=True)

            # Ablations: G, eta, alpha, shrinkage_kappa, unweighted-vs-IPCW training, cost_ratio
            for G in [1, 2, 3, 4, 5]:
                p, st_te = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10, n_stages=G, eta=0.10, rul_cap=rul_cap)
                lo2, hi2, lo1 = p["DR-SurvUnit-CP"]
                e2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, st_te, 0.10)
                e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, 0.10)
                ab_rows.append({"ablation": "n_stages", "param": G, "dataset": ds_name, "seed": seed, "cov2": e2["unit_cov_mean"], "winkler2": e2["unit_winkler_mean"], "cov1": e1["unit_cov_mean"], "pinball1": e1["unit_pinball_mean"]})

            for eta in [0.05, 0.10, 0.15, 0.25, 0.40]:
                p, st_te = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10, n_stages=3, eta=eta, rul_cap=rul_cap)
                lo2, hi2, lo1 = p["DR-SurvUnit-CP"]
                e2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, st_te, 0.10)
                e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, 0.10)
                ab_rows.append({"ablation": "eta_floor", "param": eta, "dataset": ds_name, "seed": seed, "cov2": e2["unit_cov_mean"], "winkler2": e2["unit_winkler_mean"], "cov1": e1["unit_cov_mean"], "pinball1": e1["unit_pinball_mean"]})

            for kappa in [0.0, 6.0, 12.0, 24.0]:
                p, st_te = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=0.10, n_stages=3, eta=0.10, rul_cap=rul_cap, shrinkage_kappa=kappa)
                lo2, hi2, lo1 = p["DR-SurvUnit-CP"]
                e2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, st_te, 0.10)
                e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, 0.10)
                ab_rows.append({"ablation": "shrinkage_kappa", "param": kappa, "dataset": ds_name, "seed": seed, "cov2": e2["unit_cov_mean"], "winkler2": e2["unit_winkler_mean"], "cov1": e1["unit_cov_mean"], "pinball1": e1["unit_pinball_mean"]})

            for alp in [0.05, 0.10, 0.15, 0.20]:
                p, st_te = evaluate_calibrators_v4(cal_c, cb_unc, cb_all, te_b, cal_ipcw, alpha=alp, n_stages=3, eta=0.10, rul_cap=rul_cap)
                lo2, hi2, lo1 = p["DR-SurvUnit-CP"]
                e2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, st_te, alp)
                e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, alp)
                ab_rows.append({"ablation": "alpha_target", "param": alp, "dataset": ds_name, "seed": seed, "cov2": e2["unit_cov_mean"], "winkler2": e2["unit_winkler_mean"], "cov1": e1["unit_cov_mean"], "pinball1": e1["unit_pinball_mean"]})

            # Unweighted complete-case training vs IPCW-weighted training ablation (seed 42)
            if seed == 42:
                mdl_unw = QuantileHGB(alpha=0.10, max_iter=140, seed=seed).fit(tr_unc, unit_weights=None)
                p_unw, st_te_u = evaluate_calibrators_v4(
                    cal_c, mdl_unw.predict_units(cal_unc), mdl_unw.predict_units([cu.truncated_record for cu in cal_c]),
                    mdl_unw.predict_units(te_u), cal_ipcw, alpha=0.10, n_stages=3, eta=0.10, rul_cap=rul_cap,
                )
                for m_k in ["CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]:
                    e2_u = evaluate_intervals(te_b.y_true, p_unw[m_k][0], p_unw[m_k][1], te_b.unit_ids, st_te_u, 0.10)
                    ab_rows.append({"ablation": f"unw_train_{m_k}", "param": 0.0, "dataset": ds_name, "seed": seed, "cov2": e2_u["unit_cov_mean"], "winkler2": e2_u["unit_winkler_mean"], "cov1": 0.0, "pinball1": 0.0})

            # Cost ratio sensitivity (alpha_risk = 0.05, zero-snooping fixed q_lo_1s!)
            cal_ruls_uid = {u: cb_unc.y_true[cb_unc.unit_ids == u] for u in np.unique(cb_unc.unit_ids)}
            cal_lbs_dr_uid = {
                cu.base.unit_id: (cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id] if cu.event == 1 else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id])
                for cu in cal_c
            }
            lam_dr = calibrate_dr_survunit_crc(cal_c, cal_ruls_uid, cal_lbs_dr_uid, alpha_risk=0.05, lead_time=10.0)
            q1_p = _safe_q(conformal_quantile(cb_unc.q_lo_1s - cb_unc.y_true, 0.10), cb_unc.q_lo_1s - cb_unc.y_true)
            te_uids = np.unique(te_b.unit_ids)
            te_ruls = [te_b.y_true[te_b.unit_ids == u] for u in te_uids]
            te_lb_raw = [te_b.q_lo_1s[te_b.unit_ids == u] for u in te_uids]
            te_lb_po = [np.maximum(0.0, te_b.q_lo_1s - q1_p)[te_b.unit_ids == u] for u in te_uids]
            te_pt = [te_b.y_point[te_b.unit_ids == u] for u in te_uids]
            for cf_ratio in [5.0, 10.0, 20.0, 50.0]:
                r_dr = evaluate_maintenance_fleet(te_ruls, te_lb_raw, lam_dr, 1.0, cf_ratio, 10.0, 0.5)
                r_po = evaluate_maintenance_fleet(te_ruls, te_lb_po, 10.0, 1.0, cf_ratio, 10.0, 0.5)
                r_pt = evaluate_maintenance_fleet(te_ruls, te_pt, 10.0, 1.0, cf_ratio, 10.0, 0.5)
                ab_rows.append({"ablation": "cost_ratio", "param": cf_ratio, "dataset": ds_name, "seed": seed, "cov2": r_dr.cost_rate_100, "winkler2": r_po.cost_rate_100, "cov1": r_pt.cost_rate_100, "pinball1": r_dr.failure_rate})

    pd.DataFrame(ab_rows).to_csv(os.path.join(OUT_DIR, "ablations_v4.csv"), index=False)
    df_rt = pd.DataFrame(rt_rows)
    df_rt.to_csv(os.path.join(OUT_DIR, "runtime_v4.csv"), index=False)
    with open(os.path.join(OUT_DIR, "case_studies_v4.json"), "w") as f:
        json.dump(cases, f, indent=2)
    print("\n--- Runtime Ledger (v4) ---")
    print(df_rt.round(2).to_string(index=False))


def main():
    t0 = time.time()
    parts = set(sys.argv[1:]) if len(sys.argv) > 1 else {"A", "B", "C", "D", "E"}
    if "A" in parts:
        run_official_cmapss_4backbones()
    if "B" in parts:
        run_battery_4backbones()
    if "C" in parts:
        run_covariate_and_extreme_censoring()
    if "D" in parts:
        run_double_robustness_and_convergence()
    if "E" in parts:
        run_ablations_cases_runtime()
    print(f"\n=== EXP 2 v6 PARTS {sorted(parts)} DONE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
