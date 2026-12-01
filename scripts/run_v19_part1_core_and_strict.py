"""Part 1 Benchmark Runner: Core Pilot-Frozen Calibration, Strict-vs-Practical Bridge,
Unconfounded Single-Factor Ablation, Simultaneous Bands, Uncapped Maintenance (with WC-PO-CRC),
and Dataset-Level Exact Permutation / Leave-One-Dataset-Out Statistical Inference.

Modules:
  - Side-by-side Strict Theory Mode (fixed training grid/stages/tau, random V-folds,
    no Tail-PI, inf(emptyset)=+inf) vs. Practical Finite-Fallback Mode with full diagnostics
    (empty-set fallback rate, positivity-clip rate, stage-floor hits, finite-interval rate).
  - Exchangeable-unit finite-sample Worst-Case Partial-Observability CRC (`WC-PO-CRC`)
    alongside `DR-SurvUnit-CRC`, evaluated on uncapped physical RUL with per-split exceedance
    counts, worst-split risk/severity, and Hoeffding slack.
  - Pilot-frozen censoring simulator (`pilot_units=tr_units, strip_hidden_labels=True`),
    masking all unobserved post-censoring RULs with NaN.
  - Unconfounded single-factor additive ablation at 60% censoring (matched global-to-global
    and stage-to-stage IPCW vs. AIPCW steps).
  - Dataset-level (N=8) exact 2^8=256 sign-flip permutation tests, Holm-Bonferroni
    multiplicity adjustment, per-dataset paired effects, and leave-one-dataset-out (LODO).
  - Training-side predetermined lifetime scale `train_mean_life` for strictly proper NW/NP
    and exact uncapped physical remaining cycles `u.physical_rul()` for maintenance waste.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

from concurrent.futures import ProcessPoolExecutor
import argparse
import glob
import itertools
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
_OUTER = os.path.abspath(os.path.join(_REPO_ROOT, ".."))
_cand_raw = sorted(glob.glob(os.path.join(_OUTER, "*", "raw")))
_cand_res = sorted(glob.glob(os.path.join(_OUTER, "*", "survunit_v5")))
_DEFAULT_RAW = (
    os.path.join(_REPO_ROOT, "data", "raw")
    if os.path.isdir(os.path.join(_REPO_ROOT, "data", "raw"))
    else (_cand_raw[0] if _cand_raw else os.path.join(_REPO_ROOT, "data", "raw"))
)
_DEFAULT_OUT = (
    os.path.join(_REPO_ROOT, "results")
    if os.path.isdir(os.path.join(_REPO_ROOT, "results"))
    else (_cand_res[0] if _cand_res else os.path.join(_REPO_ROOT, "results"))
)

RAW_ROOT = os.environ.get("SURVUNIT_DATA_ROOT", _DEFAULT_RAW)
OUT_DIR = os.environ.get("SURVUNIT_RESULTS_DIR", _DEFAULT_OUT)
os.makedirs(OUT_DIR, exist_ok=True)

from data_loader import UnitRecord, load_battery_dataset, load_cmapss_dataset, split_units
from phm_backbones import QuantileHGB
from survunit_core import (
    _precompute_dr_kernel_context,
    apply_industrial_censoring,
    calibrate_adaptive_csa,
    calibrate_asymmetric_survunit,
    calibrate_cell_weighted_cp,
    calibrate_csa_cutoff,
    calibrate_dr_survunit_band,
    calibrate_dr_survunit_crc,
    calibrate_dr_survunit_stage_cp,
    calibrate_ipcw_unit_cp,
    calibrate_km_prefix_impute_cqr,
    calibrate_similarity_cp,
    calibrate_survunit_crc,
    calibrate_survunit_stage_cp,
    calibrate_worstcase_po_crc,
    compute_causal_stage_bins,
    compute_tail_positivity_rate,
    compute_unit_ipcw_weights,
    conformal_quantile,
    estimate_calibration_tail_prob,
    evaluate_intervals,
    evaluate_maintenance_fleet,
    evaluate_maintenance_severity,
    evaluate_one_sided,
    evaluate_simultaneous_bands,
)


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


def exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value across N independent dataset-level paired differences."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    perm_means = np.abs((signs * d[None, :]).mean(axis=1))
    return float(np.mean(perm_means >= obs - 1e-15))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _run_dataset_crate_task(task):
    ds_name, units, c_rate = task
    t_sub = time.time()
    seeds = [42, 43, 44, 45, 46]
    alpha = 0.10
    n_stages = 3
    eta_floor = 0.10
    lead_time = 10.0
    rul_cap = 125.0 if ds_name.startswith("FD") else None
    cal_rows, maint_rows, sev_rows, abl_rows, band_rows = [], [], [], [], []

    if True:
        if True:
            for seed in seeds:
                tr_units, cal_units, te_units = split_units(units, train_frac=0.40, cal_frac=0.35, seed=seed)
                # Pilot-frozen censoring: fit hazard parameters strictly on tr_units with shared `pilot_seed=seed`,
                # then draw unit censoring times independently on tr_units and cal_units!
                tr_cens = apply_industrial_censoring(
                    tr_units, target_censor_rate=c_rate, seed=seed * 17 + 1,
                    pilot_units=tr_units, strip_hidden_labels=True, pilot_seed=seed,
                )
                cal_cens = apply_industrial_censoring(
                    cal_units, target_censor_rate=c_rate, seed=seed * 17 + 2,
                    pilot_units=tr_units, strip_hidden_labels=True, pilot_seed=seed,
                )

                tr_unc_units = [cu.base for cu in tr_cens if cu.event == 1]
                cal_unc_units = [cu.base for cu in cal_cens if cu.event == 1]
                if len(tr_unc_units) < 4 or len(cal_unc_units) < 4:
                    continue

                # Predetermined training-side lifetime scale & fixed grid / stage edges / horizon tau_train
                train_mean_life = float(np.mean([u.total_life for u in tr_units]))
                train_max_life = float(np.max([u.total_life for u in tr_units])) * 1.25
                fixed_grid_tr = np.linspace(-train_max_life, train_max_life, 240)
                tau_train, _ = estimate_calibration_tail_prob(tr_cens, eta=eta_floor)

                all_tr_cycles = np.concatenate([cu.truncated_record.cycles for cu in tr_cens])
                _, bin_edges_tr = compute_causal_stage_bins(all_tr_cycles, bin_edges=None, n_bins=n_stages)

                realized_cal_cens = 1.0 - len(cal_unc_units) / len(cal_cens)
                ipcw_map, _, ess_ratio = compute_unit_ipcw_weights(cal_cens, eta_floor=eta_floor)
                unit_equal_map = {u.unit_id: 1.0 for u in cal_unc_units}
                tr_ipcw_map, _, _ = compute_unit_ipcw_weights(tr_cens, eta_floor=eta_floor)

                model = QuantileHGB(alpha=alpha, max_iter=140, max_depth=6, seed=seed).fit(tr_unc_units, unit_weights=tr_ipcw_map)
                cb_unc = model.predict_units(cal_unc_units)
                cb_all = model.predict_units([cu.truncated_record for cu in cal_cens])
                te_b = model.predict_units(te_units)

                # Use training-predetermined stage boundaries `bin_edges_tr` across ALL modes (zero calibration stage leakage!)
                cal_stages_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=bin_edges_tr, n_bins=n_stages)
                cal_stages_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=bin_edges_tr, n_bins=n_stages)
                te_stages, _ = compute_causal_stage_bins(te_b.stage_proxy, bin_edges=bin_edges_tr, n_bins=n_stages)

                s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
                s_1s = cb_unc.q_lo_1s - cb_unc.y_true

                methods_preds = {}
                methods_diag: Dict[str, Dict] = {}

                # 1. Native-Quantile
                methods_preds["Native-Quantile"] = (te_b.q_lo_2s, te_b.q_hi_2s, te_b.q_lo_1s)

                # 2. Pooled-CQR
                q2_p = _safe_q(conformal_quantile(s_sym, alpha), s_sym)
                q1_p = _safe_q(conformal_quantile(s_1s, alpha), s_1s)
                methods_preds["Pooled-CQR"] = (
                    np.maximum(0.0, te_b.q_lo_2s - q2_p),
                    te_b.q_hi_2s + q2_p,
                    np.maximum(0.0, te_b.q_lo_1s - q1_p),
                )

                # 3. CC-Unit-CQR
                q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, unit_equal_map, alpha, finite_fallback=True)
                q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, unit_equal_map, alpha, finite_fallback=True)
                methods_preds["CC-Unit-CQR"] = (
                    np.maximum(0.0, te_b.q_lo_2s - q2_cc),
                    te_b.q_hi_2s + q2_cc,
                    np.maximum(0.0, te_b.q_lo_1s - q1_cc),
                )

                # 4. CSA-Cutoff (Oracle-C Type-I adaptation)
                q2_csa, q1_csa = calibrate_csa_cutoff(cal_cens, cb_unc, alpha=alpha, cutoff_quantile=0.35)
                methods_preds["CSA-Cutoff"] = (
                    np.maximum(0.0, te_b.q_lo_2s - q2_csa),
                    te_b.q_hi_2s + q2_csa,
                    np.maximum(0.0, te_b.q_lo_1s - q1_csa),
                )

                # 5. Adaptive-CSA (Oracle-C adaptive cutoff)
                q2_acsa, q1_acsa = calibrate_adaptive_csa(cal_cens, cb_unc, alpha=alpha, eta_floor=eta_floor, use_cox=False)
                methods_preds["Adaptive-CSA"] = (
                    np.maximum(0.0, te_b.q_lo_2s - q2_acsa),
                    te_b.q_hi_2s + q2_acsa,
                    np.maximum(0.0, te_b.q_lo_1s - q1_acsa),
                )

                # 6. Cell-Weighted-CP
                q2_cw, q1_cw = calibrate_cell_weighted_cp(cb_unc, alpha=alpha)
                methods_preds["Cell-Weighted-CP"] = (
                    np.maximum(0.0, te_b.q_lo_2s - q2_cw),
                    te_b.q_hi_2s + q2_cw,
                    np.maximum(0.0, te_b.q_lo_1s - q1_cw),
                )

                # 7. Sim-CP (strictly causal prefix on early cycles t < 10)
                lo2_sim, hi2_sim, lo1_sim = calibrate_similarity_cp(cal_unc_units, cb_unc, te_units, te_b, alpha=alpha)
                methods_preds["Sim-CP"] = (lo2_sim, hi2_sim, lo1_sim)

                # 7b. KM-Prefix-Impute (same-information observed-prefix survival baseline, M5)
                ql_kmp, qh_kmp, q1_kmp = calibrate_km_prefix_impute_cqr(cal_cens, cb_unc, cb_all, alpha=alpha, rul_cap=rul_cap)
                methods_preds["KM-Prefix-Impute"] = (
                    np.maximum(0.0, te_b.q_lo_2s - ql_kmp),
                    te_b.q_hi_2s + qh_kmp,
                    np.maximum(0.0, te_b.q_lo_1s - q1_kmp),
                )

                # 8. IPCW-SurvUnit (pure IPCW asymmetric stage-adaptive)
                ql_ip, qh_ip = calibrate_asymmetric_survunit(
                    cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, cal_stages_unc,
                    ipcw_map, alpha=alpha, min_units_per_bin=8, stage_adaptive=True,
                )
                q1_ip = calibrate_survunit_stage_cp(s_1s, cb_unc.unit_ids, cal_stages_unc, ipcw_map, alpha, min_units_per_bin=8, finite_fallback=True)
                methods_preds["IPCW-SurvUnit"] = (
                    np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_ip, te_stages)),
                    te_b.q_hi_2s + _apply_stage_map(qh_ip, te_stages),
                    np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_ip, te_stages)),
                )

                # 9. DR-SurvUnit-Strict-Global (Exact Theorem 3: fixed tau_train, fixed grid, random folds, inf fallback)
                diag_sg: Dict = {}
                allow_unb_tr = not np.isfinite(tau_train)
                ql_sg, qh_sg, q1_sg = calibrate_dr_survunit_stage_cp(
                    cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
                    alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=False,
                    rul_cap=rul_cap, strict_theory=True, fixed_grid=fixed_grid_tr,
                    fixed_tau=tau_train if np.isfinite(tau_train) else None,
                    allow_unbounded_tau=allow_unb_tr, fold_seed=seed * 31 + 3, diagnostics_out=diag_sg,
                )
                methods_preds["DR-Strict-Global"] = (
                    np.maximum(0.0, te_b.q_lo_2s - ql_sg[-1]) if np.isfinite(ql_sg[-1]) else np.zeros_like(te_b.q_lo_2s),
                    te_b.q_hi_2s + qh_sg[-1],
                    np.maximum(0.0, te_b.q_lo_1s - q1_sg[-1]) if np.isfinite(q1_sg[-1]) else np.zeros_like(te_b.q_lo_1s),
                )
                methods_diag["DR-Strict-Global"] = diag_sg

                # 10. DR-SurvUnit-Strict-Stage (Exact Corollary 1: fixed tau_train, fixed grid/stages, random folds, inf fallback)
                diag_ss: Dict = {}
                ql_ss, qh_ss, q1_ss = calibrate_dr_survunit_stage_cp(
                    cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
                    alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=True, min_unc_units=6,
                    rul_cap=rul_cap, strict_theory=True, fixed_grid=fixed_grid_tr,
                    fixed_tau=tau_train if np.isfinite(tau_train) else None,
                    allow_unbounded_tau=allow_unb_tr, fold_seed=seed * 31 + 3, diagnostics_out=diag_ss,
                )
                ql_ss_arr = _apply_stage_map(ql_ss, te_stages)
                q1_ss_arr = _apply_stage_map(q1_ss, te_stages)
                methods_preds["DR-Strict-Stage"] = (
                    np.where(np.isfinite(ql_ss_arr), np.maximum(0.0, te_b.q_lo_2s - ql_ss_arr), 0.0),
                    te_b.q_hi_2s + _apply_stage_map(qh_ss, te_stages),
                    np.where(np.isfinite(q1_ss_arr), np.maximum(0.0, te_b.q_lo_1s - q1_ss_arr), 0.0),
                )
                methods_diag["DR-Strict-Stage"] = diag_ss

                # 11. DR-SurvUnit-Global (Practical finite-fallback mode) + Matched-PAV-IPCW (m == 0)
                diag_pg: Dict = {}
                ctx_prac = _precompute_dr_kernel_context(
                    cal_cens, cb_all, cal_stages_all, eta=eta_floor, censoring_model="km",
                    rul_cap=rul_cap, n_folds=5, outcome_model="rf_prox", strict_theory=False,
                )
                diag_mpav: Dict = {}
                ql_mpav, qh_mpav, q1_mpav = calibrate_dr_survunit_stage_cp(
                    cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
                    alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=True, min_unc_units=6,
                    rul_cap=rul_cap, tail_pi=False, prefix_clip=False, zero_augmentation=True,
                    diagnostics_out=diag_mpav, _ctx=ctx_prac,
                )
                methods_preds["Matched-PAV-IPCW"] = (
                    np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_mpav, te_stages)),
                    te_b.q_hi_2s + _apply_stage_map(qh_mpav, te_stages),
                    np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_mpav, te_stages)),
                )
                methods_diag["Matched-PAV-IPCW"] = diag_mpav

                ql_drg, qh_drg, q1_drg = calibrate_dr_survunit_stage_cp(
                    cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
                    alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=False,
                    rul_cap=rul_cap, diagnostics_out=diag_pg, _ctx=ctx_prac,
                )
                methods_preds["DR-SurvUnit-Global"] = (
                    np.maximum(0.0, te_b.q_lo_2s - ql_drg[-1]),
                    te_b.q_hi_2s + qh_drg[-1],
                    np.maximum(0.0, te_b.q_lo_1s - q1_drg[-1]),
                )
                methods_diag["DR-SurvUnit-Global"] = diag_pg

                # 12. DR-SurvUnit-CP (Practical full stage-adaptive mode)
                diag_ps: Dict = {}
                ql_dr, qh_dr, q1_dr = calibrate_dr_survunit_stage_cp(
                    cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all,
                    alpha=alpha, eta=eta_floor, censoring_model="km", stage_adaptive=True, min_unc_units=6,
                    rul_cap=rul_cap, diagnostics_out=diag_ps, _ctx=ctx_prac,
                )
                methods_preds["DR-SurvUnit-CP"] = (
                    np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, te_stages)),
                    te_b.q_hi_2s + _apply_stage_map(qh_dr, te_stages),
                    np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr, te_stages)),
                )
                methods_diag["DR-SurvUnit-CP"] = diag_ps

                te_lifes = np.array([u.total_life for u in te_units], dtype=np.float64)
                tau_cal, tail_exceed_cal = compute_tail_positivity_rate(cal_cens, te_lifes, eta=eta_floor)
                tail_exceed_train = float(np.mean(te_lifes > tau_train)) if np.isfinite(tau_train) else 0.0
                mae = float(np.mean(np.abs(te_b.y_true - te_b.y_point)))

                for m_name, (lo2, hi2, lo1) in methods_preds.items():
                    lo2_c = np.maximum(0.0, lo2)
                    hi2_c = np.maximum(lo2_c, hi2)
                    lo1_c = np.maximum(0.0, lo1)
                    ev2 = evaluate_intervals(te_b.y_true, lo2_c, hi2_c, te_b.unit_ids, stages=te_stages, alpha=alpha, mean_life=train_mean_life)
                    ev1 = evaluate_one_sided(te_b.y_true, lo1_c, te_b.unit_ids, stages=te_stages, alpha=alpha, mean_life=train_mean_life)
                    d_info = methods_diag.get(m_name, {})
                    lo2_g_info = d_info.get("lo2_glob", {})
                    hi2_g_info = d_info.get("hi2_glob", {})
                    lo1_g_info = d_info.get("lo1_glob", {})
                    is_stage_m = m_name in {"DR-Strict-Stage", "DR-SurvUnit-CP", "Matched-PAV-IPCW"}
                    hi2_s_fb = [int(bool(d_info.get(f"hi2_{g}", {}).get("empty_set_fallback", False))) for g in (0, 1, 2)]
                    lo2_s_fb = [int(bool(d_info.get(f"lo2_{g}", {}).get("empty_set_fallback", False))) for g in (0, 1, 2)]
                    lo1_s_fb = [int(bool(d_info.get(f"lo1_{g}", {}).get("empty_set_fallback", False))) for g in (0, 1, 2)]
                    ef_hi2_glob = int(bool(hi2_g_info.get("empty_set_fallback", False)))
                    ef_lo2 = int(any(lo2_s_fb)) if is_stage_m else int(bool(lo2_g_info.get("empty_set_fallback", False)))
                    ef_hi2 = int(any(hi2_s_fb)) if is_stage_m else ef_hi2_glob
                    ef_lo1 = int(any(lo1_s_fb)) if is_stage_m else int(bool(lo1_g_info.get("empty_set_fallback", False)))
                    if is_stage_m:
                        stage_hits = sum(
                            int(d_info.get(f"{sk}_{g}", {}).get("stage_den_floor_hits", 0))
                            for sk in ("lo2", "hi2", "lo1")
                            for g in (0, 1, 2)
                        )
                    else:
                        stage_hits = 0
                    cal_rows.append({
                        "dataset": ds_name,
                        "censor_rate": c_rate,
                        "realized_cens": realized_cal_cens,
                        "tail_exceed_rate": tail_exceed_cal,
                        "tail_exceed_tau_train": tail_exceed_train,
                        "seed": seed,
                        "method": m_name,
                        "mae": mae,
                        "ess_ratio": ess_ratio,
                        "n_cal_unc": len(cal_unc_units),
                        "n_cal_total": len(cal_cens),
                        "train_mean_life": train_mean_life,
                        "tau_train": tau_train,
                        "tau_cal": tau_cal,
                        "cov2_unit": ev2["unit_cov_mean"],
                        "cov2_q10": ev2["unit_cov_q10"],
                        "cov2_worst_stage": ev2["worst_stage_cov"],
                        "finite_rate": ev2["finite_rate"],
                        "unit_finite_rate": ev2["unit_finite_rate"],
                        "width2": ev2["unit_width_mean"],
                        "finite_width2": ev2["unit_finite_width_mean"],
                        "winkler2": ev2["unit_winkler_mean"],
                        "finite_winkler2": ev2["unit_finite_winkler_mean"],
                        "norm_winkler2": ev2["unit_norm_winkler_mean"],
                        "finite_norm_winkler2": ev2["unit_finite_norm_winkler_mean"],
                        "cov1_unit": ev1["unit_cov_mean"],
                        "cov1_q10": ev1["unit_cov_q10"],
                        "cov1_worst_stage": ev1["worst_stage_cov"],
                        "margin1": ev1["unit_margin_mean"],
                        "pinball1": ev1["unit_pinball_mean"],
                        "norm_pinball1": ev1["unit_norm_pinball_mean"],
                        "empty_fallback_lo2": ef_lo2,
                        "empty_fallback_hi2": ef_hi2,
                        "empty_fallback_hi2_glob": ef_hi2_glob,
                        "empty_fallback_hi2_s0": hi2_s_fb[0] if is_stage_m else ef_hi2_glob,
                        "empty_fallback_hi2_s1": hi2_s_fb[1] if is_stage_m else ef_hi2_glob,
                        "empty_fallback_hi2_s2": hi2_s_fb[2] if is_stage_m else ef_hi2_glob,
                        "empty_fallback_lo1": ef_lo1,
                        "max_cdf_hi2": float(hi2_g_info.get("max_cdf", 1.0)),
                        "positivity_clip_frac": float(hi2_g_info.get("positivity_clip_frac", 0.0)),
                        "stage_den_floor_hits": int(stage_hits),
                    })

                # --- Closed-Loop Maintenance on EXACT PHYSICAL UNCAPPED RUL (M9 + C3 + WC-PO-CRC) ---
                cal_u_ids = [u.unit_id for u in cal_unc_units]
                cal_phys_ruls_uid = {u.unit_id: u.physical_rul() for u in cal_unc_units}
                cal_ruls_list = [cal_phys_ruls_uid[uid] for uid in cal_u_ids]
                cal_w_ipcw = np.array([ipcw_map.get(uid, 1.0) for uid in cal_u_ids], dtype=np.float64)
                cal_w_ones = np.ones(len(cal_u_ids), dtype=np.float64)
                cal_lb_fixed = [cb_unc.q_lo_1s[cb_unc.unit_ids == uid] for uid in cal_u_ids]
                cal_lbs_all_uid = {
                    cu.base.unit_id: (
                        cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id]
                        if cu.event == 1
                        else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id]
                    )
                    for cu in cal_cens
                }

                te_phys_ruls_list = [u.physical_rul() for u in te_units]
                te_pt_list = [te_b.y_point[te_b.unit_ids == u.unit_id] for u in te_units]
                te_nat_list = [te_b.q_lo_1s[te_b.unit_ids == u.unit_id] for u in te_units]
                te_pool_list = [methods_preds["Pooled-CQR"][2][te_b.unit_ids == u.unit_id] for u in te_units]

                for alpha_risk in [0.05, 0.10]:
                    lam_cc = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ones, alpha_risk=alpha_risk, lead_time=lead_time, w_test=1.0)
                    lam_ip = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ipcw, alpha_risk=alpha_risk, lead_time=lead_time, w_test=float(np.mean(cal_w_ipcw)))
                    lam_wc = calibrate_worstcase_po_crc(cal_cens, cal_phys_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_risk, lead_time=lead_time, loss_mode="binary")
                    diag_crc: Dict = {}
                    lam_dr = calibrate_dr_survunit_crc(
                        cal_cens, cal_phys_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_risk,
                        lead_time=lead_time, eta=eta_floor, diagnostics_out=diag_crc,
                    )

                    policies = [
                        ("Point-Threshold", te_pt_list, lead_time),
                        ("Native-q10-Policy", te_nat_list, lead_time),
                        ("Pooled-CQR-Policy", te_pool_list, lead_time),
                        ("CC-Unit-CRC", te_nat_list, lam_cc),
                        ("IPCW-SurvUnit-CRC", te_nat_list, lam_ip),
                        ("WC-PO-CRC", te_nat_list, lam_wc),
                        ("DR-SurvUnit-CRC", te_nat_list, lam_dr),
                    ]
                    unavoidable_bin = float(np.mean([float(len(r)) - 1.0 < lead_time for r in te_phys_ruls_list]))
                    for p_name, lb_list, lam in policies:
                        mr = evaluate_maintenance_fleet(
                            te_phys_ruls_list, lb_list, lam,
                            cost_preventive=1.0, cost_failure=10.0,
                            lead_time=lead_time, wasted_cycle_penalty=0.5,
                        )
                        maint_rows.append({
                            "dataset": ds_name,
                            "censor_rate": c_rate,
                            "realized_cens": realized_cal_cens,
                            "seed": seed,
                            "alpha_risk": alpha_risk,
                            "policy": p_name,
                            "lambda_hat": mr.lambda_hat,
                            "is_cycle1_inf": int(not np.isfinite(lam)),
                            "actual_cycle1_rate": mr.actual_cycle1_rate,
                            "unavoidable_floor_bin": unavoidable_bin,
                            "failure_rate": mr.failure_rate,
                            "exceeds_target": int(mr.failure_rate > alpha_risk + 1e-12),
                            "mean_cost": mr.mean_cost,
                            "cost_rate_100": mr.cost_rate_100,
                            "mean_useful_cycles": mr.mean_useful_cycles,
                            "mean_wasted_rul": mr.mean_wasted_rul,
                            "hoeffding_conc_95": (
                                0.0
                                if p_name == "WC-PO-CRC"
                                else (float(diag_crc.get("hoeffding_conc_95", np.nan)) if p_name == "DR-SurvUnit-CRC" else np.nan)
                            ),
                            "hoeffding_conc_95_raw": (
                                0.0
                                if p_name == "WC-PO-CRC"
                                else (float(diag_crc.get("hoeffding_conc_95_raw", np.nan)) if p_name == "DR-SurvUnit-CRC" else np.nan)
                            ),
                            "n_cal_total": len(cal_cens),
                            "n_cal_unc": len(cal_unc_units),
                            "n_units": mr.n_units,
                        })

                # --- Heavy 60% Censoring Deep Studies: Continuous Severity CRC, Unconfounded Ablation, & Trajectory Bands ---
                if abs(c_rate - 0.60) < 1e-9:
                    # A. Continuous Shortfall Severity Maintenance Control (alpha_sev in {0.03, 0.05})
                    for alpha_sev in [0.03, 0.05]:
                        lam_cc_s = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ones, alpha_risk=alpha_sev, lead_time=lead_time, w_test=1.0, loss_mode="severity")
                        lam_ip_s = calibrate_survunit_crc(cal_ruls_list, cal_lb_fixed, cal_w_ipcw, alpha_risk=alpha_sev, lead_time=lead_time, w_test=float(np.mean(cal_w_ipcw)), loss_mode="severity")
                        lam_wc_s = calibrate_worstcase_po_crc(cal_cens, cal_phys_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_sev, lead_time=lead_time, loss_mode="severity")
                        lam_dr_b = calibrate_dr_survunit_crc(cal_cens, cal_phys_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_sev, lead_time=lead_time, eta=eta_floor, loss_mode="binary")
                        lam_dr_s = calibrate_dr_survunit_crc(cal_cens, cal_phys_ruls_uid, cal_lbs_all_uid, alpha_risk=alpha_sev, lead_time=lead_time, eta=eta_floor, loss_mode="severity")
                        sev_pols = [
                            ("Point-Threshold", te_pt_list, lead_time),
                            ("Pooled-CQR-Policy", te_pool_list, lead_time),
                            ("CC-CRC-Sev", te_nat_list, lam_cc_s),
                            ("IPCW-CRC-Sev", te_nat_list, lam_ip_s),
                            ("WC-PO-CRC-Sev", te_nat_list, lam_wc_s),
                            ("DR-CRC-Binary", te_nat_list, lam_dr_b),
                            ("DR-SurvUnit-CRC-Sev", te_nat_list, lam_dr_s),
                        ]
                        unavoidable_sev = float(np.mean([
                            max(0.0, min(1.0, (lead_time - (float(len(r)) - 1.0)) / lead_time))
                            for r in te_phys_ruls_list
                        ]))
                        for sp_name, lb_list, lam_s in sev_pols:
                            ev_s = evaluate_maintenance_severity(te_phys_ruls_list, lb_list, lam_s, lead_time=lead_time)
                            sev_rows.append({
                                "dataset": ds_name,
                                "seed": seed,
                                "alpha_sev": alpha_sev,
                                "policy": sp_name,
                                "is_cycle1_inf": int(not np.isfinite(lam_s)),
                                "unavoidable_floor_sev": unavoidable_sev,
                                "exceeds_target": int(ev_s["severity_loss"] > alpha_sev + 1e-12),
                                **ev_s,
                            })

                    # B. Unconfounded Single-Factor Component Ablation (M4: strict one-factor-at-a-time!)
                    # Global track: all G=1 (stage_adaptive=False), including matched-grid/fold/PAV zero-augmentation IPCW!
                    ql_cc_g, qh_cc_g = calibrate_asymmetric_survunit(
                        cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, cal_stages_unc,
                        unit_equal_map, alpha=alpha, stage_adaptive=False,
                    )
                    q1_cc_g = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, unit_equal_map, alpha, finite_fallback=True)

                    ql_ip_g, qh_ip_g = calibrate_asymmetric_survunit(
                        cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, cal_stages_unc,
                        ipcw_map, alpha=alpha, stage_adaptive=False,
                    )
                    q1_ip_g = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, ipcw_map, alpha, finite_fallback=True)

                    ql_a0, qh_a0, q1_a0 = calibrate_dr_survunit_stage_cp(
                        cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all, alpha=alpha, eta=eta_floor,
                        censoring_model="km", stage_adaptive=False, rul_cap=rul_cap,
                        tail_pi=False, prefix_clip=False, zero_augmentation=True, _ctx=ctx_prac,
                    )
                    ql_a1, qh_a1, q1_a1 = calibrate_dr_survunit_stage_cp(
                        cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all, alpha=alpha, eta=eta_floor,
                        censoring_model="km", stage_adaptive=False, rul_cap=rul_cap,
                        tail_pi=False, prefix_clip=False, zero_augmentation=False, _ctx=ctx_prac,
                    )
                    ql_a2, qh_a2, q1_a2 = calibrate_dr_survunit_stage_cp(
                        cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all, alpha=alpha, eta=eta_floor,
                        censoring_model="km", stage_adaptive=False, rul_cap=rul_cap,
                        tail_pi=False, prefix_clip=True, zero_augmentation=False, _ctx=ctx_prac,
                    )
                    # Stage-matched pure IPCW (m=0 on identical grid/folds/PAV/shrinkage) vs pure AIPCW (m!=0, no prefix_clip, no tail_pi)
                    ql_a0_st, qh_a0_st, q1_a0_st = calibrate_dr_survunit_stage_cp(
                        cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all, alpha=alpha, eta=eta_floor,
                        censoring_model="km", stage_adaptive=True, min_unc_units=6, rul_cap=rul_cap,
                        tail_pi=False, prefix_clip=False, zero_augmentation=True, _ctx=ctx_prac,
                    )
                    ql_a1_st, qh_a1_st, q1_a1_st = calibrate_dr_survunit_stage_cp(
                        cal_cens, cb_unc, cb_all, cal_stages_unc, cal_stages_all, alpha=alpha, eta=eta_floor,
                        censoring_model="km", stage_adaptive=True, min_unc_units=6, rul_cap=rul_cap,
                        tail_pi=False, prefix_clip=False, zero_augmentation=False, _ctx=ctx_prac,
                    )

                    abl_variants = {
                        "0_CC-Asym-Global": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_cc_g[-1]),
                            te_b.q_hi_2s + qh_cc_g[-1],
                            np.maximum(0.0, te_b.q_lo_1s - q1_cc_g),
                        ),
                        "1_IPCW-Asym-Global": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_ip_g[-1]),
                            te_b.q_hi_2s + qh_ip_g[-1],
                            np.maximum(0.0, te_b.q_lo_1s - q1_ip_g),
                        ),
                        "1b_IPCW-MatchedGridPAV-Global": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_a0[-1]),
                            te_b.q_hi_2s + qh_a0[-1],
                            np.maximum(0.0, te_b.q_lo_1s - q1_a0[-1]),
                        ),
                        "2_DR-Pure-AIPCW-Global": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_a1[-1]),
                            te_b.q_hi_2s + qh_a1[-1],
                            np.maximum(0.0, te_b.q_lo_1s - q1_a1[-1]),
                        ),
                        "3_DR-Plus-PrefixClip-Global": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_a2[-1]),
                            te_b.q_hi_2s + qh_a2[-1],
                            np.maximum(0.0, te_b.q_lo_1s - q1_a2[-1]),
                        ),
                        "4_DR-Plus-TailPI-Global": methods_preds["DR-SurvUnit-Global"],
                        "5_DR-Full-StageG3": methods_preds["DR-SurvUnit-CP"],
                        "S1_IPCW-Asym-StageG3": methods_preds["IPCW-SurvUnit"],
                        "S1b_IPCW-MatchedGridPAV-StageG3": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_a0_st, te_stages)),
                            te_b.q_hi_2s + _apply_stage_map(qh_a0_st, te_stages),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_a0_st, te_stages)),
                        ),
                        "S2_DR-Pure-AIPCW-StageG3": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_a1_st, te_stages)),
                            te_b.q_hi_2s + _apply_stage_map(qh_a1_st, te_stages),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_a1_st, te_stages)),
                        ),
                    }
                    for v_name, (lo_v, hi_v, lo1_v) in abl_variants.items():
                        lo_vc = np.maximum(0.0, lo_v)
                        hi_vc = np.maximum(lo_vc, hi_v)
                        lo1_vc = np.maximum(0.0, lo1_v)
                        ev2_v = evaluate_intervals(te_b.y_true, lo_vc, hi_vc, te_b.unit_ids, stages=te_stages, alpha=alpha, mean_life=train_mean_life)
                        ev1_v = evaluate_one_sided(te_b.y_true, lo1_vc, te_b.unit_ids, stages=te_stages, alpha=alpha, mean_life=train_mean_life)
                        abl_rows.append({
                            "dataset": ds_name, "seed": seed, "variant": v_name,
                            "cov2_unit": ev2_v["unit_cov_mean"], "cov2_q10": ev2_v["unit_cov_q10"],
                            "winkler2": ev2_v["unit_winkler_mean"], "norm_winkler2": ev2_v["unit_norm_winkler_mean"],
                            "cov1_unit": ev1_v["unit_cov_mean"], "pinball1": ev1_v["unit_pinball_mean"],
                            "norm_pinball1": ev1_v["unit_norm_pinball_mean"],
                        })

                    # C. Simultaneous Trajectory-Uniform Bands: Strict vs Pure-Prefix Finite vs Practical+TailPI
                    sup_lo_cc, sup_hi_cc, sup_1s_cc, sup_w = [], [], [], []
                    for uid in cal_u_ids:
                        m_u = cb_unc.unit_ids == uid
                        sup_lo_cc.append(float(np.max(cb_unc.q_lo_2s[m_u] - cb_unc.y_true[m_u])))
                        sup_hi_cc.append(float(np.max(cb_unc.y_true[m_u] - cb_unc.q_hi_2s[m_u])))
                        sup_1s_cc.append(float(np.max(cb_unc.q_lo_1s[m_u] - cb_unc.y_true[m_u])))
                        sup_w.append(float(ipcw_map.get(uid, 1.0)))
                    sup_lo_arr = np.asarray(sup_lo_cc)
                    sup_hi_arr = np.asarray(sup_hi_cc)
                    sup_1s_arr = np.asarray(sup_1s_cc)
                    sup_w_arr = np.asarray(sup_w)
                    uid_arr = np.asarray(cal_u_ids)

                    ql_ccb = calibrate_ipcw_unit_cp(sup_lo_arr, uid_arr, unit_equal_map, alpha / 2.0, finite_fallback=True)
                    qh_ccb = calibrate_ipcw_unit_cp(sup_hi_arr, uid_arr, unit_equal_map, alpha / 2.0, finite_fallback=True)
                    q1_ccb = calibrate_ipcw_unit_cp(sup_1s_arr, uid_arr, unit_equal_map, alpha, finite_fallback=True)

                    ql_ipb = calibrate_ipcw_unit_cp(sup_lo_arr, uid_arr, ipcw_map, alpha / 2.0, finite_fallback=True)
                    qh_ipb = calibrate_ipcw_unit_cp(sup_hi_arr, uid_arr, ipcw_map, alpha / 2.0, finite_fallback=True)
                    q1_ipb = calibrate_ipcw_unit_cp(sup_1s_arr, uid_arr, ipcw_map, alpha, finite_fallback=True)

                    diag_b_strict: Dict = {}
                    ql_bs, qh_bs, q1_bs = calibrate_dr_survunit_band(
                        cal_cens, cb_unc, cb_all, alpha=alpha, eta=eta_floor, censoring_model="km",
                        rul_cap=rul_cap, strict_theory=True, fixed_grid=fixed_grid_tr,
                        fixed_tau=tau_train if np.isfinite(tau_train) else None,
                        allow_unbounded_tau=allow_unb_tr, fold_seed=seed * 31 + 3, diagnostics_out=diag_b_strict,
                    )
                    diag_b_nopi: Dict = {}
                    ql_bn, qh_bn, q1_bn = calibrate_dr_survunit_band(
                        cal_cens, cb_unc, cb_all, alpha=alpha, eta=eta_floor, censoring_model="km",
                        rul_cap=rul_cap, tail_pi=False, strict_theory=False, diagnostics_out=diag_b_nopi,
                    )
                    diag_b_prac: Dict = {}
                    ql_bp, qh_bp, q1_bp = calibrate_dr_survunit_band(
                        cal_cens, cb_unc, cb_all, alpha=alpha, eta=eta_floor, censoring_model="km",
                        rul_cap=rul_cap, tail_pi=True, strict_theory=False, diagnostics_out=diag_b_prac,
                    )

                    band_map = {
                        "Pooled-CQR": methods_preds["Pooled-CQR"],
                        "DR-SurvUnit-CP (Cycle-Avg)": methods_preds["DR-SurvUnit-CP"],
                        "CC-Band": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_ccb),
                            te_b.q_hi_2s + qh_ccb,
                            np.maximum(0.0, te_b.q_lo_1s - q1_ccb),
                        ),
                        "IPCW-Band": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_ipb),
                            te_b.q_hi_2s + qh_ipb,
                            np.maximum(0.0, te_b.q_lo_1s - q1_ipb),
                        ),
                        "DR-Band (Strict Theory)": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_bs) if np.isfinite(ql_bs) else np.zeros_like(te_b.q_lo_2s),
                            te_b.q_hi_2s + qh_bs,
                            np.maximum(0.0, te_b.q_lo_1s - q1_bs) if np.isfinite(q1_bs) else np.zeros_like(te_b.q_lo_1s),
                        ),
                        "DR-Band (Finite, No Tail-PI)": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_bn),
                            te_b.q_hi_2s + qh_bn,
                            np.maximum(0.0, te_b.q_lo_1s - q1_bn),
                        ),
                        "DR-Band (Practical + Tail-PI)": (
                            np.maximum(0.0, te_b.q_lo_2s - ql_bp),
                            te_b.q_hi_2s + qh_bp,
                            np.maximum(0.0, te_b.q_lo_1s - q1_bp),
                        ),
                    }
                    b_diags = {
                        "DR-Band (Strict Theory)": diag_b_strict,
                        "DR-Band (Finite, No Tail-PI)": diag_b_nopi,
                        "DR-Band (Practical + Tail-PI)": diag_b_prac,
                    }
                    for b_name, (blo2, bhi2, blo1) in band_map.items():
                        ev_b = evaluate_simultaneous_bands(
                            te_b.y_true, blo2, bhi2, blo1, te_b.unit_ids, alpha=alpha, mean_life=train_mean_life
                        )
                        if rul_cap is not None:
                            ev_b_cap = evaluate_simultaneous_bands(
                                te_b.y_true, blo2, np.minimum(bhi2, float(rul_cap)), blo1,
                                te_b.unit_ids, alpha=alpha, mean_life=train_mean_life,
                            )
                        else:
                            ev_b_cap = ev_b
                        bd_hi = b_diags.get(b_name, {}).get("band_hi2", {})
                        band_rows.append({
                            "dataset": ds_name,
                            "seed": seed,
                            "method": b_name,
                            "empty_fallback_hi2": int(bool(bd_hi.get("empty_set_fallback", False))),
                            "max_cdf_hi2": float(bd_hi.get("max_cdf", 1.0)),
                            "capped_sim_cov2": ev_b_cap["sim_cov2"],
                            "capped_finite_band_rate": ev_b_cap["finite_band_rate"],
                            "capped_finite_norm_band_width": ev_b_cap["finite_norm_band_width"],
                            **ev_b,
                        })

    print(f"[Part1 {ds_name} c={c_rate:.2f}] done in {time.time() - t_sub:.1f}s", flush=True)
    return cal_rows, maint_rows, sev_rows, abl_rows, band_rows


def grouped_5cluster_sign_flip_p(ds_names: List[str], diffs: np.ndarray) -> float:
    """Sensitivity permutation p-value flipping all 4 C-MAPSS FD subsets together as 1 cluster + 4 battery fleets (2^5=32)."""
    bat_idx = [i for i, nm in enumerate(ds_names) if not nm.startswith("FD")]
    fd_idx = [i for i, nm in enumerate(ds_names) if nm.startswith("FD")]
    obs = abs(float(np.mean(diffs)))
    hits = 0
    signs_5 = list(itertools.product([-1.0, 1.0], repeat=len(bat_idx) + 1))
    for svec in signs_5:
        d_perm = diffs.copy()
        for bi, pos in enumerate(bat_idx):
            d_perm[pos] *= svec[bi]
        for pos in fd_idx:
            d_perm[pos] *= svec[-1]
        if abs(float(np.mean(d_perm))) >= obs - 1e-15:
            hits += 1
    return float(hits) / float(len(signs_5))


def run_all_part1(max_workers: Optional[int] = None):
    t0 = time.time()
    datasets = load_all_eight_datasets()
    censor_rates = [0.0, 0.20, 0.40, 0.60]
    tasks = [(ds_name, units, c_rate) for ds_name, units in datasets.items() for c_rate in censor_rates]
    default_w = min(len(tasks), max(1, (os.cpu_count() or 4) // 2))
    n_workers = max(1, min(len(tasks), int(max_workers))) if max_workers is not None else default_w
    print(f"Dispatching {len(tasks)} (dataset, censor_rate) tasks across {n_workers} workers...", flush=True)
    cal_rows, maint_rows, sev_rows, abl_rows, band_rows = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for c_r, m_r, s_r, a_r, b_r in ex.map(_run_dataset_crate_task, tasks):
            cal_rows.extend(c_r)
            maint_rows.extend(m_r)
            sev_rows.extend(s_r)
            abl_rows.extend(a_r)
            band_rows.extend(b_r)

    df_cal = pd.DataFrame(cal_rows)
    df_maint = pd.DataFrame(maint_rows)
    df_sev = pd.DataFrame(sev_rows)
    df_abl = pd.DataFrame(abl_rows)
    df_band = pd.DataFrame(band_rows)

    df_cal.to_csv(os.path.join(OUT_DIR, "v19_main_calibration.csv"), index=False)
    df_maint.to_csv(os.path.join(OUT_DIR, "v19_main_maintenance.csv"), index=False)
    df_sev.to_csv(os.path.join(OUT_DIR, "v19_continuous_crc.csv"), index=False)
    df_abl.to_csv(os.path.join(OUT_DIR, "v19_ablation_60.csv"), index=False)
    df_band.to_csv(os.path.join(OUT_DIR, "v19_simultaneous_bands.csv"), index=False)

    # --- Dataset-Level (N=8) Exact Sign-Flip Permutation, Domain Split, & 2^5 Cluster Sensitivity ---
    inf_rows = []
    baselines_cmp = [
        "Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "CSA-Cutoff",
        "Adaptive-CSA", "Cell-Weighted-CP", "Sim-CP", "KM-Prefix-Impute",
        "IPCW-SurvUnit", "Matched-PAV-IPCW",
    ]
    primary_8 = [b for b in baselines_cmp if b not in {"KM-Prefix-Impute", "Matched-PAV-IPCW"}]
    for c_rate in [0.20, 0.40, 0.60]:
        sub = df_cal[np.isclose(df_cal["censor_rate"], c_rate)]
        for metric in ["norm_winkler2", "norm_pinball1", "cov2_q10"]:
            ds_piv = sub.groupby(["dataset", "method"])[metric].mean().unstack("method")
            ds_names = list(ds_piv.index)
            bat_mask = np.array([not nm.startswith("FD") for nm in ds_names], dtype=bool)
            eng_mask = ~bat_mask
            raw_ps_9, tmp_records = [], []
            for base in baselines_cmp:
                diffs = (ds_piv["DR-SurvUnit-CP"] - ds_piv[base]).to_numpy()
                p_exact = exact_sign_flip_p(diffs)
                p_grp5 = grouped_5cluster_sign_flip_p(ds_names, diffs)
                lodo_means = [
                    float(np.mean(np.delete(diffs, i))) for i in range(len(diffs))
                ]
                no_tju_idx = [i for i, dsn in enumerate(ds_names) if dsn != "TJU"]
                mean_no_tju = float(np.mean(diffs[no_tju_idx]))
                raw_ps_9.append(p_exact)
                tmp_records.append({
                    "censor_rate": c_rate,
                    "metric": metric,
                    "baseline": base,
                    "dr_mean_8ds": float(ds_piv["DR-SurvUnit-CP"].mean()),
                    "base_mean_8ds": float(ds_piv[base].mean()),
                    "paired_diff_mean": float(np.mean(diffs)),
                    "paired_diff_median": float(np.median(diffs)),
                    "bat_mean_diff": float(np.mean(diffs[bat_mask])),
                    "eng_mean_diff": float(np.mean(diffs[eng_mask])),
                    "ds_wins_of_8": int(np.sum(diffs < 0.0)) if metric != "cov2_q10" else int(np.sum(diffs > 0.0)),
                    "lodo_worst_diff": float(np.max(lodo_means)) if metric != "cov2_q10" else float(np.min(lodo_means)),
                    "diff_excluding_TJU": mean_no_tju,
                    "exact_signflip_p": p_exact,
                    "grouped_5cluster_p": p_grp5,
                })
            adj_ps_9 = holm_bonferroni(raw_ps_9)
            idx_p8 = [i for i, r in enumerate(tmp_records) if r["baseline"] in primary_8]
            adj_p8_vals = holm_bonferroni([raw_ps_9[i] for i in idx_p8])
            adj_p8_map = {tmp_records[idx_p8[k]]["baseline"]: adj_p8_vals[k] for k in range(len(idx_p8))}
            for rec, ap_all in zip(tmp_records, adj_ps_9):
                rec["holm_adjusted_p"] = adj_p8_map.get(rec["baseline"], ap_all)
                rec["holm_adjusted_p_all10"] = ap_all
                inf_rows.append(rec)

    df_inf = pd.DataFrame(inf_rows)
    df_inf.to_csv(os.path.join(OUT_DIR, "v19_dataset_inference.csv"), index=False)

    print(f"\n=== PART 1 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print("\n--- Calibration @ 60% (Pilot-Frozen, Train-Scale Proper NW/NP, Strict vs Practical) ---")
    c60 = df_cal[np.isclose(df_cal["censor_rate"], 0.60)]
    print(c60.groupby("method")[["cov2_unit", "cov2_q10", "unit_finite_rate", "finite_norm_winkler2", "cov1_unit", "norm_pinball1", "empty_fallback_hi2"]].mean().round(4).to_string())

    print("\n--- Unconfounded Component Ablation @ 60% ---")
    print(df_abl.groupby("variant")[["cov2_unit", "cov2_q10", "norm_winkler2", "cov1_unit", "norm_pinball1"]].mean().round(4).to_string())

    print("\n--- Simultaneous Trajectory Bands @ 60% ---")
    print(df_band.groupby("method")[["sim_cov2", "sim_cov1", "avg_cov2", "finite_band_rate", "finite_norm_band_width", "empty_fallback_hi2"]].mean().round(4).to_string())

    print("\n--- Maintenance Binary @ 60% (Uncapped Physical RUL + WC-PO-CRC + Worst-Split Diagnostics) ---")
    m60 = df_maint[np.isclose(df_maint["censor_rate"], 0.60)]
    m_agg = m60.groupby(["alpha_risk", "policy"]).agg(
        fail_mean=("failure_rate", "mean"),
        fail_max=("failure_rate", "max"),
        n_exceed=("exceeds_target", "sum"),
        cr100_mean=("cost_rate_100", "mean"),
        waste_mean=("mean_wasted_rul", "mean"),
        inf_rate=("is_cycle1_inf", "mean"),
    )
    print(m_agg.round(4).to_string())

    print("\n--- Continuous Severity CRC @ 60% (Uncapped Physical RUL + Worst-Split Diagnostics) ---")
    s_agg = df_sev.groupby(["alpha_sev", "policy"]).agg(
        sev_mean=("severity_loss", "mean"),
        sev_max=("severity_loss", "max"),
        n_exceed=("exceeds_target", "sum"),
        cat_mean=("catastrophic_rate", "mean"),
        cr100_mean=("cost_rate_100", "mean"),
        waste_mean=("mean_wasted_rul", "mean"),
        aop_mean=("op_availability", "mean"),
    )
    print(s_agg.round(4).to_string())

    print("\n--- Dataset-Level Exact Sign-Flip Inference @ 60% (norm_winkler2) ---")
    print(df_inf[(np.isclose(df_inf["censor_rate"], 0.60)) & (df_inf["metric"] == "norm_winkler2")].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SurvUnit Part 1: Core Pilot-Frozen Benchmark & Strict Bridge")
    parser.add_argument("--workers", type=int, default=None, help="Maximum parallel worker processes")
    args = parser.parse_args()
    run_all_part1(max_workers=args.workers)
