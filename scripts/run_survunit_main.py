"""Experiment 1 (v4 Flagship): Multi-Dataset Right-Censored Calibration & Risk-Controlled Maintenance.

Compares 8 calibration methods (including v3 pure IPCW vs v4 Cross-Fitted Exact Martingale DR-SurvUnit-CP)
and 6 maintenance policies (including Partial-Observability DR-SurvUnit-CRC) across:
  - 8 real PHM datasets (MIT, HUST, TJU, XJTU, C-MAPSS FD001..FD004)
  - 4 industrial right-censoring rates: 0%, 20%, 40%, 60%
  - 5 unit-level random seeds (160 full folds)
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import UnitRecord, load_battery_dataset, load_cmapss_dataset, split_units
from phm_backbones import QuantileHGB
from survunit_core import (
    apply_industrial_censoring,
    calibrate_asymmetric_survunit,
    calibrate_csa_cutoff,
    calibrate_dr_survunit_crc,
    calibrate_dr_survunit_stage_cp,
    calibrate_ipcw_unit_cp,
    calibrate_survunit_crc,
    calibrate_survunit_stage_cp,
    compute_causal_stage_bins,
    compute_tail_positivity_rate,
    compute_unit_ipcw_weights,
    conformal_quantile,
    evaluate_intervals,
    evaluate_maintenance_fleet,
    evaluate_one_sided,
)

RAW_ROOT = os.path.join(ROOT, "02_数据", "raw")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def load_all_eight_datasets() -> Dict[str, List[UnitRecord]]:
    ds: Dict[str, List[UnitRecord]] = {}
    for name in ["MIT", "HUST", "TJU", "XJTU"]:
        ds[name] = load_battery_dataset(RAW_ROOT, name)
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        tr, _ = load_cmapss_dataset(RAW_ROOT, fd)
        ds[fd] = tr
    return ds


def _safe_q(q: float, scores: np.ndarray) -> float:
    return float(np.max(scores)) if not np.isfinite(q) else float(q)


def _apply_stage_map(qmap: Dict[int, float], stages: np.ndarray) -> np.ndarray:
    return np.array([qmap.get(int(g), qmap[-1]) for g in stages], dtype=np.float64)


def run_single_fold(
    ds_name: str,
    units: List[UnitRecord],
    censor_rate: float,
    seed: int,
    alpha: float = 0.10,
    n_stages: int = 3,
    eta_floor: float = 0.10,
    lead_time: float = 10.0,
    maint_only: bool = False,
):
    tr_units, cal_units, te_units = split_units(units, train_frac=0.40, cal_frac=0.35, seed=seed)
    tr_cens = apply_industrial_censoring(tr_units, target_censor_rate=censor_rate, seed=seed * 17 + 1)
    cal_cens = apply_industrial_censoring(cal_units, target_censor_rate=censor_rate, seed=seed * 17 + 2)

    tr_unc_units = [cu.base for cu in tr_cens if cu.event == 1]
    if len(tr_unc_units) < 6:
        order = np.argsort([cu.observed_duration for cu in tr_cens])
        tr_unc_units = [tr_cens[i].base for i in order[: max(6, len(tr_unc_units))]]

    cal_unc_units = [cu.base for cu in cal_cens if cu.event == 1]
    if len(cal_unc_units) < 4:
        return [], []

    realized_cal_cens = 1.0 - len(cal_unc_units) / len(cal_cens)
    ipcw_map, _, ess_ratio = compute_unit_ipcw_weights(cal_cens, eta_floor=eta_floor)
    unit_equal_map = {u.unit_id: 1.0 for u in cal_unc_units}
    tr_ipcw_map, _, _ = compute_unit_ipcw_weights(tr_cens, eta_floor=eta_floor)

    model = QuantileHGB(alpha=alpha, max_iter=140, max_depth=6, seed=seed).fit(tr_unc_units, unit_weights=tr_ipcw_map)
    cb_unc = model.predict_units(cal_unc_units)
    cb_all = model.predict_units([cu.truncated_record for cu in cal_cens])
    te_b = model.predict_units(te_units)

    all_cal_cycles = np.concatenate([cu.truncated_record.cycles for cu in cal_cens])
    _, bin_edges = compute_causal_stage_bins(all_cal_cycles, bin_edges=None, n_bins=n_stages)
    cal_stages_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=bin_edges, n_bins=n_stages)
    cal_stages_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=bin_edges, n_bins=n_stages)
    te_stages, _ = compute_causal_stage_bins(te_b.stage_proxy, bin_edges=bin_edges, n_bins=n_stages)

    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true

    methods_preds = {}

    # 1. Native-Quantile
    methods_preds["Native-Quantile"] = (cb_unc.q_lo_1s, cb_all.q_lo_1s, te_b.q_lo_2s, te_b.q_hi_2s, te_b.q_lo_1s)

    # 2. Pooled-CQR
    q2_p = _safe_q(conformal_quantile(s_sym, alpha), s_sym)
    q1_p = _safe_q(conformal_quantile(s_1s, alpha), s_1s)
    methods_preds["Pooled-CQR"] = (
        np.maximum(0.0, cb_unc.q_lo_1s - q1_p),
        np.maximum(0.0, cb_all.q_lo_1s - q1_p),
        np.maximum(0.0, te_b.q_lo_2s - q2_p),
        te_b.q_hi_2s + q2_p,
        np.maximum(0.0, te_b.q_lo_1s - q1_p),
    )

    cal_rows = []
    if not maint_only:
        # 3. CC-Unit-CQR
        q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, unit_equal_map, alpha, finite_fallback=True)
        q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, unit_equal_map, alpha, finite_fallback=True)
        methods_preds["CC-Unit-CQR"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - q1_cc),
            np.maximum(0.0, cb_all.q_lo_1s - q1_cc),
            np.maximum(0.0, te_b.q_lo_2s - q2_cc),
            te_b.q_hi_2s + q2_cc,
            np.maximum(0.0, te_b.q_lo_1s - q1_cc),
        )

        # 4. CC-Unit-Stage
        ql_cc, qh_cc = calibrate_asymmetric_survunit(
            cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, cal_stages_unc,
            unit_equal_map, alpha=alpha, min_units_per_bin=8, stage_adaptive=True,
        )
        q1_ccs = calibrate_survunit_stage_cp(s_1s, cb_unc.unit_ids, cal_stages_unc, unit_equal_map, alpha, min_units_per_bin=8, finite_fallback=True)
        methods_preds["CC-Unit-Stage"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - _apply_stage_map(q1_ccs, cal_stages_unc)),
            np.maximum(0.0, cb_all.q_lo_1s - _apply_stage_map(q1_ccs, cal_stages_all)),
            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_cc, te_stages)),
            te_b.q_hi_2s + _apply_stage_map(qh_cc, te_stages),
            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_ccs, te_stages)),
        )

        # 4b. CSA-Cutoff (Candes, Lei & Ren 2023 adaptation)
        q2_csa, q1_csa = calibrate_csa_cutoff(cal_cens, cb_unc, alpha=alpha, cutoff_quantile=0.35)
        methods_preds["CSA-Cutoff"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - q1_csa),
            np.maximum(0.0, cb_all.q_lo_1s - q1_csa),
            np.maximum(0.0, te_b.q_lo_2s - q2_csa),
            te_b.q_hi_2s + q2_csa,
            np.maximum(0.0, te_b.q_lo_1s - q1_csa),
        )

        # 5. IPCW-SurvUnit-Sym (ablation)
        q2_sym = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, ipcw_map, alpha, finite_fallback=True)
        q1_sym = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, ipcw_map, alpha, finite_fallback=True)
        methods_preds["IPCW-SurvUnit-Sym"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - q1_sym),
            np.maximum(0.0, cb_all.q_lo_1s - q1_sym),
            np.maximum(0.0, te_b.q_lo_2s - q2_sym),
            te_b.q_hi_2s + q2_sym,
            np.maximum(0.0, te_b.q_lo_1s - q1_sym),
        )

        # 6. IPCW-SurvUnit (v3 pure IPCW asymmetric stage-adaptive)
        ql_ip, qh_ip = calibrate_asymmetric_survunit(
            cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, cal_stages_unc,
            ipcw_map, alpha=alpha, min_units_per_bin=8, stage_adaptive=True,
        )
        q1_ip = calibrate_survunit_stage_cp(s_1s, cb_unc.unit_ids, cal_stages_unc, ipcw_map, alpha, min_units_per_bin=8, finite_fallback=True)
        methods_preds["IPCW-SurvUnit"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - _apply_stage_map(q1_ip, cal_stages_unc)),
            np.maximum(0.0, cb_all.q_lo_1s - _apply_stage_map(q1_ip, cal_stages_all)),
            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_ip, te_stages)),
            te_b.q_hi_2s + _apply_stage_map(qh_ip, te_stages),
            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_ip, te_stages)),
        )

        rul_cap = 125.0 if ds_name.startswith("FD") else None

        # 7. DR-SurvUnit-Global (v4 Martingale AIPCW global)
        ql_drg, qh_drg, q1_drg = calibrate_dr_survunit_stage_cp(
            cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
            alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=False, rul_cap=rul_cap,
        )
        methods_preds["DR-SurvUnit-Global"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - q1_drg[-1]),
            np.maximum(0.0, cb_all.q_lo_1s - q1_drg[-1]),
            np.maximum(0.0, te_b.q_lo_2s - ql_drg[-1]),
            te_b.q_hi_2s + qh_drg[-1],
            np.maximum(0.0, te_b.q_lo_1s - q1_drg[-1]),
        )

        # 8. DR-SurvUnit-CP (v4 FULL: Cross-Fitted Exact Martingale AIPCW + F_u-Predictable Bounds + Ratio-AIPCW Stage Shrinkage)
        ql_dr, qh_dr, q1_dr = calibrate_dr_survunit_stage_cp(
            cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
            alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=True, min_unc_units=6, rul_cap=rul_cap,
        )
        methods_preds["DR-SurvUnit-CP"] = (
            np.maximum(0.0, cb_unc.q_lo_1s - _apply_stage_map(q1_dr, cal_stages_unc)),
            np.maximum(0.0, cb_all.q_lo_1s - _apply_stage_map(q1_dr, cal_stages_all)),
            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, te_stages)),
            te_b.q_hi_2s + _apply_stage_map(qh_dr, te_stages),
            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr, te_stages)),
        )

        tau_cal, tail_exceed_rate = compute_tail_positivity_rate(
            cal_cens, np.array([u.total_life for u in te_units], dtype=np.float64), eta=eta_floor
        )

        mae = float(np.mean(np.abs(te_b.y_true - te_b.y_point)))
        for m_name, (_, _, lo2, hi2, lo1) in methods_preds.items():
            lo2_c = np.maximum(0.0, lo2)
            hi2_c = np.maximum(lo2_c, hi2)
            lo1_c = np.maximum(0.0, lo1)
            ev2 = evaluate_intervals(te_b.y_true, lo2_c, hi2_c, te_b.unit_ids, stages=te_stages, alpha=alpha)
            ev1 = evaluate_one_sided(te_b.y_true, lo1_c, te_b.unit_ids, stages=te_stages, alpha=alpha)
            cal_rows.append({
                "dataset": ds_name,
                "censor_rate": censor_rate,
                "realized_cens": realized_cal_cens,
                "tail_exceed_rate": tail_exceed_rate,
                "seed": seed,
                "method": m_name,
                "mae": mae,
                "ess_ratio": ess_ratio,
                "n_cal_unc": len(cal_unc_units),
                "cov2_unit": ev2["unit_cov_mean"],
                "cov2_q10": ev2["unit_cov_q10"],
                "cov2_worst_stage": ev2["worst_stage_cov"],
                "width2": ev2["unit_width_mean"],
                "winkler2": ev2["unit_winkler_mean"],
                "cov1_unit": ev1["unit_cov_mean"],
                "cov1_q10": ev1["unit_cov_q10"],
                "cov1_worst_stage": ev1["worst_stage_cov"],
                "margin1": ev1["unit_margin_mean"],
                "pinball1": ev1["unit_pinball_mean"],
                "stage0_cov2": ev2.get("stage0_cov", np.nan),
                "stage1_cov2": ev2.get("stage1_cov", np.nan),
                "stage2_cov2": ev2.get("stage2_cov", np.nan),
            })

    # --- Maintenance Policies (Theorem 4: ZERO DATA-SNOOPING on fixed training-stage q_lo_1s!) ---
    cal_u_ids = np.unique(cb_unc.unit_ids)
    cal_ruls_list = [cb_unc.y_true[cb_unc.unit_ids == u] for u in cal_u_ids]
    cal_w_ipcw = np.array([ipcw_map.get(u, 1.0) for u in cal_u_ids], dtype=np.float64)
    cal_w_ones = np.ones(len(cal_u_ids), dtype=np.float64)

    # Strictly fixed training-stage backbone lower quantile q_lo_1s (zero calibration reuse -> exact exchangeability!)
    cal_lb_fixed = [cb_unc.q_lo_1s[cb_unc.unit_ids == u] for u in cal_u_ids]
    cal_ruls_uid = {u: cb_unc.y_true[cb_unc.unit_ids == u] for u in cal_u_ids}
    cal_lbs_all_uid = {
        cu.base.unit_id: (
            cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id]
            if cu.event == 1
            else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id]
        )
        for cu in cal_cens
    }

    te_u_ids = np.unique(te_b.unit_ids)
    te_ruls_list = [te_b.y_true[te_b.unit_ids == u] for u in te_u_ids]
    te_pt_list = [te_b.y_point[te_b.unit_ids == u] for u in te_u_ids]
    te_nat_list = [te_b.q_lo_1s[te_b.unit_ids == u] for u in te_u_ids]
    te_pool_list = [methods_preds["Pooled-CQR"][4][te_b.unit_ids == u] for u in te_u_ids]

    maint_rows = []
    for alpha_risk in [0.05, 0.10]:
        lam_cc = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ones, alpha_risk=alpha_risk, lead_time=lead_time, w_test=1.0)
        lam_ip = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ipcw, alpha_risk=alpha_risk, lead_time=lead_time, w_test=float(np.mean(cal_w_ipcw)))
        lam_dr = calibrate_dr_survunit_crc(cal_cens, cal_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_risk, lead_time=lead_time, eta=eta_floor)

        policies = [
            ("Point-Threshold", te_pt_list, lead_time),
            ("Native-q10-Policy", te_nat_list, lead_time),
            ("Pooled-CQR-Policy", te_pool_list, lead_time),
            ("CC-Unit-CRC", te_nat_list, lam_cc),
            ("IPCW-SurvUnit-CRC", te_nat_list, lam_ip),
            ("DR-SurvUnit-CRC", te_nat_list, lam_dr),
        ]
        for p_name, lb_list, lam in policies:
            mr = evaluate_maintenance_fleet(
                te_ruls_list, lb_list, lam,
                cost_preventive=1.0, cost_failure=10.0,
                lead_time=lead_time, wasted_cycle_penalty=0.5,
            )
            maint_rows.append({
                "dataset": ds_name,
                "censor_rate": censor_rate,
                "seed": seed,
                "alpha_risk": alpha_risk,
                "policy": p_name,
                "lambda_hat": mr.lambda_hat,
                "failure_rate": mr.failure_rate,
                "mean_cost": mr.mean_cost,
                "cost_rate_100": mr.cost_rate_100,
                "mean_useful_cycles": mr.mean_useful_cycles,
                "mean_wasted_rul": mr.mean_wasted_rul,
                "n_units": mr.n_units,
            })

    return cal_rows, maint_rows


def main():
    t0 = time.time()
    maint_only = "--maint-only" in sys.argv[1:]
    datasets = load_all_eight_datasets()
    censor_rates = [0.0, 0.20, 0.40, 0.60]
    seeds = [42, 43, 44, 45, 46]

    all_cal, all_maint = [], []
    for ds_name, units in datasets.items():
        ds_t0 = time.time()
        for c_rate in censor_rates:
            for seed in seeds:
                c_rows, m_rows = run_single_fold(ds_name, units, c_rate, seed, maint_only=maint_only)
                all_cal.extend(c_rows)
                all_maint.extend(m_rows)
        print(f"[{ds_name}] done in {time.time() - ds_t0:.1f}s", flush=True)

    df_maint = pd.DataFrame(all_maint)
    df_maint.to_csv(os.path.join(OUT_DIR, "main_maintenance.csv"), index=False)
    if maint_only:
        df_cal = pd.read_csv(os.path.join(OUT_DIR, "main_calibration.csv"))
    else:
        df_cal = pd.DataFrame(all_cal)
        assert np.all(np.isfinite(df_cal["winkler2"]))
        df_cal.to_csv(os.path.join(OUT_DIR, "main_calibration.csv"), index=False)

    # Paired Wilcoxon tests comparing DR-SurvUnit-CP vs ALL baselines (including v3 IPCW-SurvUnit!)
    stats_rows = []
    for scope_name, sub_df in [
        ("censored_only", df_cal[df_cal["censor_rate"] > 0.0]),
        ("censor_40_60", df_cal[df_cal["censor_rate"] >= 0.40]),
        ("censor_60", df_cal[df_cal["censor_rate"] == 0.60]),
    ]:
        piv_w = sub_df.pivot_table(index=["dataset", "censor_rate", "seed"], columns="method", values="winkler2")
        piv_p = sub_df.pivot_table(index=["dataset", "censor_rate", "seed"], columns="method", values="pinball1")
        piv_q2 = sub_df.pivot_table(index=["dataset", "censor_rate", "seed"], columns="method", values="cov2_q10")
        piv_c2 = sub_df.pivot_table(index=["dataset", "censor_rate", "seed"], columns="method", values="cov2_unit")
        for base in ["Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "CSA-Cutoff", "IPCW-SurvUnit"]:
            for mname, piv, better in [
                ("winkler2", piv_w, "lower"),
                ("pinball1", piv_p, "lower"),
                ("cov2_q10", piv_q2, "higher"),
                ("cov2_unit", piv_c2, "higher"),
            ]:
                a = piv["DR-SurvUnit-CP"].to_numpy()
                b = piv[base].to_numpy()
                valid = np.abs(a - b) > 1e-12
                _, pval = wilcoxon(a[valid], b[valid]) if valid.sum() >= 5 else (0.0, 1.0)
                win_rate = float(np.mean(a < b)) if better == "lower" else float(np.mean(a > b))
                stats_rows.append({
                    "scope": scope_name, "metric": mname, "baseline": base,
                    "dr_mean": float(np.mean(a)), "base_mean": float(np.mean(b)),
                    "delta": float(np.mean(a - b)), "win_rate": win_rate, "wilcoxon_p": float(pval),
                })

    for ar in [0.05, 0.10]:
        sub_m = df_maint[(df_maint["alpha_risk"] == ar) & (df_maint["censor_rate"] > 0.0)]
        piv_cost = sub_m.pivot_table(index=["dataset", "censor_rate", "seed"], columns="policy", values="cost_rate_100")
        piv_fail = sub_m.pivot_table(index=["dataset", "censor_rate", "seed"], columns="policy", values="failure_rate")
        piv_waste = sub_m.pivot_table(index=["dataset", "censor_rate", "seed"], columns="policy", values="mean_wasted_rul")
        for base in ["Point-Threshold", "Native-q10-Policy", "Pooled-CQR-Policy", "CC-Unit-CRC", "IPCW-SurvUnit-CRC"]:
            for mname, piv in [(f"maint_cr100_a{ar}", piv_cost), (f"maint_fail_a{ar}", piv_fail), (f"maint_waste_a{ar}", piv_waste)]:
                a = piv["DR-SurvUnit-CRC"].to_numpy()
                b = piv[base].to_numpy()
                valid = np.abs(a - b) > 1e-12
                _, pval = wilcoxon(a[valid], b[valid]) if valid.sum() >= 5 else (0.0, 1.0)
                stats_rows.append({
                    "scope": "censored_only", "metric": mname, "baseline": base,
                    "dr_mean": float(np.mean(a)), "base_mean": float(np.mean(b)),
                    "delta": float(np.mean(a - b)), "win_rate": float(np.mean(a < b)), "wilcoxon_p": float(pval),
                })

    df_stats = pd.DataFrame(stats_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "wilcoxon_tests.csv"), index=False)

    print(f"\n=== EXP 1 v5 DONE in {time.time() - t0:.1f}s ===")
    print(df_cal.groupby(["censor_rate", "method"])[["cov2_unit", "cov2_q10", "width2", "winkler2", "cov1_unit", "cov1_q10", "pinball1", "tail_exceed_rate"]].mean().round(4).to_string())
    print("\n--- Maintenance (alpha_risk = 0.05 & 0.10, with Renewal-Reward CR_100) ---")
    print(df_maint.groupby(["alpha_risk", "censor_rate", "policy"])[["failure_rate", "cost_rate_100", "mean_cost", "mean_wasted_rul"]].mean().round(4).to_string())
    print("\n--- Key Wilcoxon Tests (censor_40_60 & censor_60) ---")
    print(df_stats[df_stats["scope"].isin(["censor_40_60", "censor_60"])].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
