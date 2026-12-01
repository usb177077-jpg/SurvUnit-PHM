"""Part 2 Benchmark Runner: Physically Isolated Native NASA C-MAPSS, Stress Censoring & Maintenance,
Exact 4-Corner Discrete Bounded Oracle Covariate-Shift Study + Disjoint Target-Pool Real Shift,
and Relaxed/Hazard-Capped LP MNAR Sensitivity Comparators + Retrospective Teardown Diagnostics.

Modules:
  - Exact discrete bounded Z in {-2,-1,0,1,2} with true w*(z) in [0.25, 3.0] (zero clipping),
    exact finite-sum integer conditional CDF m0*(q | z), exact G*(tau | z) >= 0.16 > eta = 0.10
    on preset tau = 90, all four DR^2 corners evaluated across K in {80, 160, 320, 640} (200 trials).
  - Two-stage physically isolated native pre-truncated C-MAPSS calibration via
    `load_cmapss_native_calibration_only` (Stage 1 never opens RUL_FD*.txt), observed-prefix
    trajectory evaluation, and verification of `IPCW-Cox == Adaptive-CSA`.
  - Real-fleet covariate shift splitting target units into disjoint unlabeled adaptation pool vs.
    held-out evaluation pool (2-fold cross-rotated) strictly on post-burn-in cycles t >= 10.
  - Compares Naive CAR, 8 MNAR sensitivity envelopes (IPCW and AIPCW variants including exact
    Fréchet-Hoeffding Relaxed-LP `b_LP`, Hazard-Capped `b*_disc`, Plug-in `m_hat`, Centered-MAD,
    Dist.-Free `v<=1/2`, and Pure-IPCW baselines), and the Retrospective-Audit proxy; quantifies
    teardown proxy underestimation frequency P(Gamma_hat < Gamma*) and worst single-split risk.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import platform
import sys
import time
import warnings
from typing import Dict, List, Optional

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import sklearn
from scipy.special import erf
from sklearn.isotonic import IsotonicRegression

import glob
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

from data_loader import (
    UnitRecord,
    attach_cmapss_isolated_eval_labels,
    load_battery_dataset,
    load_cmapss_dataset,
    load_cmapss_native_calibration_only,
    split_units,
)
from phm_backbones import DualPredictionBundle, QuantileHGB
from survunit_core import (
    CensoredUnitRecord,
    _make_stratified_folds,
    _precompute_dr_kernel_context,
    apply_industrial_censoring,
    calibrate_adaptive_csa,
    calibrate_cell_weighted_cp,
    calibrate_dr2_shift_stage_cp,
    calibrate_dr_survunit_crc,
    calibrate_dr_survunit_landmark,
    calibrate_dr_survunit_stage_cp,
    calibrate_gamma_robust_dr,
    calibrate_ipcw_shift_cp,
    calibrate_ipcw_unit_cp,
    calibrate_km_prefix_impute_cqr,
    calibrate_similarity_cp,
    calibrate_survunit_crc,
    calibrate_weighted_cc_unit_cqr,
    calibrate_worstcase_po_crc,
    compute_causal_stage_bins,
    compute_operational_availability,
    compute_unit_ipcw_weights,
    conformal_quantile,
    estimate_covariate_shift_weights,
    estimate_teardown_gamma_audit,
    evaluate_intervals,
    evaluate_maintenance_fleet,
    evaluate_one_sided,
    km_censoring_table,
    martingale_aipcw_unit_values,
)


def _apply_stage_map(qmap: Dict[int, float], stages: np.ndarray) -> np.ndarray:
    return np.array([qmap.get(int(g), qmap[-1]) for g in stages], dtype=np.float64)


def _filter_bundle_min_cycle(b: DualPredictionBundle, min_cycle: float) -> DualPredictionBundle:
    m = b.cycles >= float(min_cycle)
    return DualPredictionBundle(
        y_true=b.y_true[m],
        y_point=b.y_point[m],
        q_lo_2s=b.q_lo_2s[m],
        q_hi_2s=b.q_hi_2s[m],
        q_lo_1s=b.q_lo_1s[m],
        unit_ids=b.unit_ids[m],
        cycles=b.cycles[m],
        stage_proxy=b.stage_proxy[m],
    )


def _filter_bundle_gt_cycle(b: DualPredictionBundle, t0_cycle: int) -> DualPredictionBundle:
    """Strictly post-landmark filter `cycles > t0_cycle` matching calibration mask `cycles > t0_cycle`."""
    m = b.cycles > float(t0_cycle)
    return DualPredictionBundle(
        y_true=b.y_true[m],
        y_point=b.y_point[m],
        q_lo_2s=b.q_lo_2s[m],
        q_hi_2s=b.q_hi_2s[m],
        q_lo_1s=b.q_lo_1s[m],
        unit_ids=b.unit_ids[m],
        cycles=b.cycles[m],
        stage_proxy=b.stage_proxy[m],
    )


# ---------------------------------------------------------------------------
# 1. Physically Isolated Native Pre-Truncated NASA C-MAPSS
# ---------------------------------------------------------------------------
def _run_native_single_split(task_args):
    fd, seed = task_args
    # Stage 1: Load ONLY train_{fd}.txt and test_{fd}.txt (RUL_{fd}.txt is NEVER opened!)
    tr_all, cal_native, eval_unlabeled, eval_pos = load_cmapss_native_calibration_only(RAW_ROOT, fd, seed=seed, rul_cap=125.0)
    # Split RTF train engines into cal_rtf (matching |cal_native| for 50.0% native calibration censoring) and remaining backbone_train
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr_all))
    n_cal_rtf = len(cal_native)
    cal_rtf = [tr_all[i] for i in perm[:n_cal_rtf]]
    bb_train = [tr_all[i] for i in perm[n_cal_rtf:]]

    # Verify zero hidden labels on BOTH cal_native AND eval_unlabeled prior to scoring
    for u in cal_native + eval_unlabeled:
        assert np.all(np.isnan(u.rul)) and u.total_life == float(len(u.cycles))

    cal_cens: List[CensoredUnitRecord] = []
    for u in cal_rtf:
        cal_cens.append(CensoredUnitRecord(
            base=u, truncated_record=u, observed_duration=float(u.total_life),
            event=1, censor_time=float("inf"),
        ))
    for u in cal_native:
        obs_len = float(len(u.cycles))
        cal_cens.append(CensoredUnitRecord(
            base=u, truncated_record=u, observed_duration=obs_len,
            event=0, censor_time=obs_len,
        ))
    native_rate = float(np.mean([cu.event == 0 for cu in cal_cens]))
    train_mean_life = float(np.mean([u.total_life for u in bb_train]))

    mdl = QuantileHGB(alpha=0.10, max_iter=140, max_depth=6, seed=seed).fit(bb_train)
    cb_unc = mdl.predict_units(cal_rtf)
    cb_all = mdl.predict_units([cu.truncated_record for cu in cal_cens])
    te_b_unlab = mdl.predict_units(eval_unlabeled)

    tr_cycles = np.concatenate([u.cycles for u in bb_train])
    _, be = compute_causal_stage_bins(tr_cycles, None, 3)
    st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
    st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)
    st_te, _ = compute_causal_stage_bins(te_b_unlab.stage_proxy, be, 3)

    cal_w_cox, _, _ = compute_unit_ipcw_weights(cal_cens, eta_floor=0.10, use_cox=True)
    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true
    u_eq = {u.unit_id: 1.0 for u in cal_rtf}

    # Verify algebraic equivalence of Adaptive-CSA and IPCW-Cox under native censoring (censor_time=inf on events)
    q2_ac, q1_ac = calibrate_adaptive_csa(cal_cens, cb_unc, alpha=0.10, use_cox=True)
    q2_ip = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, cal_w_cox, 0.10, finite_fallback=True)
    q1_ip = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, cal_w_cox, 0.10, finite_fallback=True)
    split_diff = max(abs(q2_ac - q2_ip), abs(q1_ac - q1_ip))

    preds = {}
    q_hi_snap = {}
    preds["Native-Quantile"] = (np.maximum(0.0, te_b_unlab.q_lo_2s), te_b_unlab.q_hi_2s, np.maximum(0.0, te_b_unlab.q_lo_1s))
    q_hi_snap["Native-Quantile"] = (0.0, 0.0, 0.0)
    q2_p = conformal_quantile(s_sym, 0.10)
    q1_p = conformal_quantile(s_1s, 0.10)
    preds["Pooled-CQR"] = (np.maximum(0.0, te_b_unlab.q_lo_2s - q2_p), te_b_unlab.q_hi_2s + q2_p, np.maximum(0.0, te_b_unlab.q_lo_1s - q1_p))
    q_hi_snap["Pooled-CQR"] = (float(q2_p), float(q2_p), float(q2_p))
    q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, u_eq, 0.10, finite_fallback=True)
    q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, u_eq, 0.10, finite_fallback=True)
    preds["CC-Unit-CQR"] = (np.maximum(0.0, te_b_unlab.q_lo_2s - q2_cc), te_b_unlab.q_hi_2s + q2_cc, np.maximum(0.0, te_b_unlab.q_lo_1s - q1_cc))
    q_hi_snap["CC-Unit-CQR"] = (float(q2_cc), float(q2_cc), float(q2_cc))
    q2_cw, q1_cw = calibrate_cell_weighted_cp(cb_unc, alpha=0.10)
    preds["Cell-Weighted-CP"] = (np.maximum(0.0, te_b_unlab.q_lo_2s - q2_cw), te_b_unlab.q_hi_2s + q2_cw, np.maximum(0.0, te_b_unlab.q_lo_1s - q1_cw))
    q_hi_snap["Cell-Weighted-CP"] = (float(q2_cw), float(q2_cw), float(q2_cw))
    preds["Sim-CP"] = calibrate_similarity_cp(cal_rtf, cb_unc, eval_unlabeled, te_b_unlab, alpha=0.10)
    q_hi_snap["Sim-CP"] = (float("nan"), float("nan"), float("nan"))
    ql_kmp, qh_kmp, q1_kmp = calibrate_km_prefix_impute_cqr(cal_cens, cb_unc, cb_all, alpha=0.10, rul_cap=125.0)
    preds["KM-Prefix-Impute"] = (
        np.maximum(0.0, te_b_unlab.q_lo_2s - ql_kmp),
        te_b_unlab.q_hi_2s + qh_kmp,
        np.maximum(0.0, te_b_unlab.q_lo_1s - q1_kmp),
    )
    q_hi_snap["KM-Prefix-Impute"] = (float(qh_kmp), float(qh_kmp), float(qh_kmp))
    preds["IPCW-Cox / Adaptive-CSA"] = (np.maximum(0.0, te_b_unlab.q_lo_2s - q2_ip), te_b_unlab.q_hi_2s + q2_ip, np.maximum(0.0, te_b_unlab.q_lo_1s - q1_ip))
    q_hi_snap["IPCW-Cox / Adaptive-CSA"] = (float(q2_ip), float(q2_ip), float(q2_ip))

    for cm_key, m_lbl in [("km", "DR-SurvUnit-KM"), ("cox", "DR-SurvUnit-Cox"), ("dyn_cox", "DR-SurvUnit-DynCox")]:
        ql, qh, q1 = calibrate_dr_survunit_stage_cp(
            cal_cens, cb_unc, cb_all, st_unc, st_all, alpha=0.10, eta=0.10,
            censoring_model=cm_key, rul_cap=125.0,
        )
        lo = np.maximum(0.0, te_b_unlab.q_lo_2s - _apply_stage_map(ql, st_te))
        preds[m_lbl] = (lo, np.maximum(lo, te_b_unlab.q_hi_2s + _apply_stage_map(qh, st_te)), np.maximum(0.0, te_b_unlab.q_lo_1s - _apply_stage_map(q1, st_te)))
        q_hi_snap[m_lbl] = (float(qh.get(0, qh[-1])), float(qh.get(1, qh[-1])), float(qh.get(2, qh[-1])))

    # Stage 2 (Isolated Post-Calibration Scorer): Open RUL_{fd}.txt ONLY NOW for held-out eval_pos!
    eval_test = attach_cmapss_isolated_eval_labels(RAW_ROOT, fd, eval_pos, eval_unlabeled, rul_cap=125.0)
    y_eval = np.concatenate([u.rul for u in eval_test])
    fin_idx = [int(np.where(te_b_unlab.unit_ids == u.unit_id)[0][-1]) for u in eval_test]
    fin_m = np.asarray(fin_idx, dtype=np.int64)
    arch = platform.machine()
    cmapss_dir = (
        os.path.join(RAW_ROOT, "cmapss", "CMAPSSData")
        if os.path.isfile(os.path.join(RAW_ROOT, "cmapss", "CMAPSSData", f"train_{fd}.txt"))
        else os.path.join(RAW_ROOT, "cmapss")
    )
    h_obj = hashlib.sha256()
    file_hashes: Dict[str, str] = {}
    for key_h, fn in (("train", f"train_{fd}.txt"), ("test", f"test_{fd}.txt"), ("rul", f"RUL_{fd}.txt")):
        fp = os.path.join(cmapss_dir, fn)
        assert os.path.isfile(fp), f"Missing C-MAPSS raw file for SHA-256 verification: {fp}"
        with open(fp, "rb") as f_in:
            raw_b = f_in.read()
            h_obj.update(raw_b)
            file_hashes[key_h] = hashlib.sha256(raw_b).hexdigest()
    inp_sha12 = h_obj.hexdigest()[:12]
    assert inp_sha12 != hashlib.sha256(b"").hexdigest()[:12], "Empty SHA-256 hash!"

    split_rows = []
    for m_name, (lo2, hi2, lo1) in preds.items():
        e_pref2 = evaluate_intervals(y_eval, lo2, hi2, te_b_unlab.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
        e_pref1 = evaluate_one_sided(y_eval, lo1, te_b_unlab.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
        e_fin2 = evaluate_intervals(y_eval[fin_m], lo2[fin_m], hi2[fin_m], te_b_unlab.unit_ids[fin_m], alpha=0.10, mean_life=train_mean_life)
        e_fin1 = evaluate_one_sided(y_eval[fin_m], lo1[fin_m], te_b_unlab.unit_ids[fin_m], alpha=0.10, mean_life=train_mean_life)
        qs0, qs1, qs2 = q_hi_snap.get(m_name, (float("nan"), float("nan"), float("nan")))
        split_rows.append({
            "dataset": fd, "seed": seed, "native_censor_rate": native_rate, "method": m_name,
            "pref_cov2": e_pref2["unit_cov_mean"], "pref_q10": e_pref2["unit_cov_q10"],
            "pref_winkler": e_pref2["unit_winkler_mean"], "pref_nw": e_pref2["unit_norm_winkler_mean"],
            "pref_cov1": e_pref1["unit_cov_mean"], "pref_pinball": e_pref1["unit_pinball_mean"],
            "final_cov2": e_fin2["unit_cov_mean"], "final_winkler": e_fin2["unit_winkler_mean"],
            "final_cov1": e_fin1["unit_cov_mean"], "final_pinball": e_fin1["unit_pinball_mean"],
            "q_hi_s0": qs0, "q_hi_s1": qs1, "q_hi_s2": qs2,
            "platform_arch": arch, "sklearn_ver": sklearn.__version__,
            "numpy_ver": np.__version__, "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
            "input_sha256_12": inp_sha12,
            "sha256_train": file_hashes["train"],
            "sha256_test": file_hashes["test"],
            "sha256_rul": file_hashes["rul"],
        })
    return split_rows, split_diff


def run_native_isolated_cmapss(max_workers: Optional[int] = None):
    print("\n=== 1. Physically Isolated Native Pre-Truncated NASA C-MAPSS (FD001..FD004 x 5 Seeds) ===", flush=True)
    tasks = [(fd, seed) for fd in ["FD001", "FD002", "FD003", "FD004"] for seed in [42, 43, 44, 45, 46]]
    default_w = min(len(tasks), max(1, (os.cpu_count() or 4) // 2))
    n_w = max(1, min(len(tasks), int(max_workers))) if max_workers is not None else default_w
    rows = []
    max_csa_ipcw_diff = 0.0
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for s_rows, s_diff in ex.map(_run_native_single_split, tasks):
            rows.extend(s_rows)
            max_csa_ipcw_diff = max(max_csa_ipcw_diff, s_diff)
    assert max_csa_ipcw_diff < 1e-12, f"Expected exact algebraic equality, got {max_csa_ipcw_diff}"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "v19_native_cmapss.csv"), index=False)
    print(f"  Verified max |Adaptive-CSA - IPCW-Cox| == {max_csa_ipcw_diff:.2e} across all 20 splits")
    print(df.groupby("method")[["final_cov2", "final_winkler", "final_cov1", "final_pinball", "pref_cov2", "pref_winkler"]].mean().round(4).to_string())


# ---------------------------------------------------------------------------
# 2. Exact 4-Corner Discrete Bounded Oracle 2x2 Study + Independent-Pool Real Shift (Fixes C4 & M3)
# ---------------------------------------------------------------------------
def run_shift_exact_2x2_and_real_indep():
    print("\n=== 2A. Exact 4-Corner Discrete Bounded Oracle Covariate-Shift Study (K in {80,160,320,640} x 200 Trials) ===", flush=True)
    rng = np.random.default_rng(20261901)
    # Finite discrete support Z in {-2, -1, 0, 1, 2} -> exact bounded w*(z) in [0.25, 3.0], E_Pcal[w*(Z)] == 1.0!
    z_vals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    p_cal = np.array([0.24, 0.26, 0.24, 0.16, 0.10])   # sums to 1.00
    p_test = np.array([0.06, 0.12, 0.22, 0.30, 0.30])  # sums to 1.00
    w_map = p_test / p_cal  # [0.25, 0.461538..., 0.916666..., 1.875, 3.0] -> exact, strictly bounded in [0.25, 3.0]!
    assert abs(float(np.sum(p_cal)) - 1.0) < 1e-15 and abs(float(np.sum(p_test)) - 1.0) < 1e-15
    assert abs(float(np.sum(p_cal * w_map)) - 1.0) < 1e-15

    # Preset finite integer horizon tau = 90; integer lifetime E | Z=z uniform on {e_lo(z), ..., e_hi(z)} subset {20..90}
    tau = 90
    e_ranges = {
        -2.0: np.arange(20, 46),   # 26 integers
        -1.0: np.arange(28, 56),   # 28 integers
        0.0: np.arange(36, 66),    # 30 integers
        1.0: np.arange(46, 78),    # 32 integers
        2.0: np.arange(56, 91),    # 35 integers (all <= tau = 90 -> P(E <= tau) == 1.0 identically!)
    }
    # Discrete score S | (E=e, Z=z): S = 0.85*z + 0.03*(e - 50) + eps, where eps in {-1.5, -0.5, 0.5, 1.5} w.p. [0.2, 0.3, 0.3, 0.2]
    eps_vals = np.array([-1.5, -0.5, 0.5, 1.5])
    eps_probs = np.array([0.20, 0.30, 0.30, 0.20])

    # Discrete geometric censoring hazard h_c(z) in (0, 1) s.t. G*(tau | z) = (1 - h_c(z))^tau >= 0.16 > eta = 0.10!
    h_map = {
        -2.0: 0.012,
        -1.0: 0.014,
        0.0: 0.016,
        1.0: 0.018,
        2.0: 0.020,   # (0.98)^90 = 0.162311 > eta = 0.10!
    }
    eta = 0.10
    alpha = 0.10
    grid = np.linspace(-3.5, 5.5, 181)
    Q = len(grid)

    # Precompute EXACT finite-sum oracle conditional CDFs m0*(q | z) and m*(q | z, E > u) for u in {1..tau}!
    m0_exact: Dict[float, np.ndarray] = {}
    m_u_exact: Dict[float, np.ndarray] = {}  # shape (tau + 1, Q) for u = 0..tau
    for zv in z_vals:
        es = e_ranges[zv]
        pe = 1.0 / len(es)
        # Joint grid over (e, eps)
        s_mat = 0.85 * zv + 0.03 * (es[:, None] - 50.0) + eps_vals[None, :]  # (len(es), 4)
        cdf_per_e = np.sum(eps_probs[None, :, None] * (s_mat[:, :, None] <= grid[None, None, :]), axis=1)  # (len(es), Q)
        m0_exact[zv] = np.mean(cdf_per_e, axis=0)
        mu_arr = np.zeros((tau + 1, Q), dtype=np.float64)
        for u in range(tau + 1):
            surv_e = es > u
            if np.any(surv_e):
                mu_arr[u] = np.mean(cdf_per_e[surv_e], axis=0)
            else:
                mu_arr[u] = 1.0
        m_u_exact[zv] = mu_arr

    # Exact target-domain population CDF F*_{test}(q) = sum_z p_test(z) * m0*(q | z)
    F_test_true = np.sum([pt * m0_exact[zv] for pt, zv in zip(p_test, z_vals)], axis=0)
    idx_qstar = int(np.searchsorted(F_test_true, 1.0 - alpha, side="left"))
    q_fixed = float(grid[idx_qstar])
    f_true_at_q = float(F_test_true[idx_qstar])

    def _draw_exact_sample(n: int, probs_z: np.ndarray):
        z_idx = rng.choice(len(z_vals), size=n, p=probs_z)
        Z = z_vals[z_idx]
        E = np.empty(n, dtype=np.int64)
        for i, zv in enumerate(Z):
            es = e_ranges[float(zv)]
            E[i] = int(es[rng.integers(0, len(es))])
        eps = rng.choice(eps_vals, size=n, p=eps_probs)
        S = 0.85 * Z + 0.03 * (E - 50.0) + eps
        return Z, z_idx, E.astype(np.float64), S

    rows_2x2 = []
    u_times = np.arange(1, tau + 1, dtype=np.float64)
    for K in [80, 160, 320, 640]:
        N_te_pool = K * 2
        N_eval = 4000
        for trial in range(200):
            Z_cal, z_idx_cal, E_cal, S_cal = _draw_exact_sample(K, p_cal)
            h_cal = np.array([h_map[float(zv)] for zv in Z_cal], dtype=np.float64)
            C_cal = rng.geometric(h_cal).astype(np.float64)
            T_cal = np.minimum(E_cal, C_cal)
            D_cal = (E_cal <= C_cal).astype(np.int64)
            cens_rate = float(np.mean(D_cal == 0))

            Z_te_pool, z_idx_te, _, _ = _draw_exact_sample(N_te_pool, p_test)
            _, _, _, S_ev = _draw_exact_sample(N_eval, p_test)

            # Exact oracle censoring survival G*(u | Z_k) = (1 - h(Z_k))^u >= 0.162311 > eta = 0.10 on full {1..tau}!
            G_r_true = np.power(1.0 - h_cal[:, None], u_times[None, :])
            m_censor_true = np.stack([m_u_exact[float(zv)][1:] for zv in Z_cal], axis=0)  # u = 1..tau -> shape (K, tau, Q)
            m_early_true = np.stack([m_u_exact[float(zv)][0] for zv in Z_cal], axis=0)

            U_obs = np.zeros((K, Q), dtype=np.float64)
            unc = D_cal == 1
            U_obs[unc] = (S_cal[unc, None] <= grid[None, :]).astype(np.float64)

            psi_dr = martingale_aipcw_unit_values(
                T_cal, D_cal, U_obs, m_censor_true, u_times, G_r_true, eta=eta, m_at_early_cens=m_early_true
            )
            psi_ipcw = martingale_aipcw_unit_values(
                T_cal, D_cal, U_obs, np.zeros_like(m_censor_true), u_times, G_r_true, eta=eta
            )

            w_good = w_map[z_idx_cal]
            w_bad = np.ones(K, dtype=np.float64)  # completely ignores shift!
            w_good_n = w_good / np.sum(w_good)
            w_bad_n = w_bad / np.sum(w_bad)

            m0_cal_good = np.stack([m0_exact[float(zv)] for zv in Z_cal], axis=0)
            m0_te_good = np.stack([m0_exact[float(zv)] for zv in Z_te_pool], axis=0)
            # Deliberately misspecified m0_bad(q | z): inverted Z-slope!
            m0_cal_bad = np.stack([m0_exact[float(-zv)] for zv in Z_cal], axis=0)
            m0_te_bad = np.stack([m0_exact[float(-zv)] for zv in Z_te_pool], axis=0)

            w_cc = w_good[unc] / max(float(np.sum(w_good[unc])), 1e-12)
            est_map = {
                "CC-Unweighted": U_obs[unc].mean(axis=0) if np.any(unc) else np.zeros(Q),
                "Weighted-CP (Good w)": np.sum(w_cc[:, None] * U_obs[unc], axis=0) if np.any(unc) else np.zeros(Q),
                "IPCW-Shift (Good w)": np.sum(w_good_n[:, None] * psi_ipcw, axis=0),
                "DR-Shift-1st (Bad w)": np.sum(w_bad_n[:, None] * psi_dr, axis=0),
                "DR-Shift-1st (Good w)": np.sum(w_good_n[:, None] * psi_dr, axis=0),
                "DR2 (Bad w, Bad m0)": m0_te_bad.mean(axis=0) + np.sum(w_bad_n[:, None] * (psi_dr - m0_cal_bad), axis=0),
                "DR2 (Good w, Bad m0)": m0_te_bad.mean(axis=0) + np.sum(w_good_n[:, None] * (psi_dr - m0_cal_bad), axis=0),
                "DR2 (Bad w, Good m0)": m0_te_good.mean(axis=0) + np.sum(w_bad_n[:, None] * (psi_dr - m0_cal_good), axis=0),
                "DR2 (Good w, Good m0)": m0_te_good.mean(axis=0) + np.sum(w_good_n[:, None] * (psi_dr - m0_cal_good), axis=0),
            }
            for m_name, f_raw in est_map.items():
                f_iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), f_raw)
                cdf_err = float(f_raw[idx_qstar] - f_true_at_q)
                sup_err = float(np.max(np.abs(f_iso - F_test_true)))
                idx = int(np.searchsorted(f_iso, 1.0 - alpha, side="left"))
                q_hat = float(grid[idx]) if idx < Q else float("inf")
                cov = float(np.mean(S_ev <= q_hat))
                rows_2x2.append({
                    "K": K, "trial": trial, "method": m_name, "censor_rate": cens_rate,
                    "cdf_bias_qstar": cdf_err, "sup_cdf_err": sup_err, "q_hat": q_hat, "coverage": cov,
                })

    df_2x2 = pd.DataFrame(rows_2x2)
    df_2x2.to_csv(os.path.join(OUT_DIR, "v19_dr2_shift_2x2_exact.csv"), index=False)
    agg_2x2 = df_2x2.groupby(["K", "method"]).agg(
        cens=("censor_rate", "mean"),
        cdf_bias=("cdf_bias_qstar", "mean"),
        cdf_rmse=("cdf_bias_qstar", lambda s: float(np.sqrt(np.mean(s ** 2)))),
        cdf_se=("cdf_bias_qstar", lambda s: float(np.std(s, ddof=1) / np.sqrt(len(s)))),
        cov_mean=("coverage", "mean"),
        cov_sd=("coverage", "std"),
    )
    print(agg_2x2.loc[320].round(5).to_string(), flush=True)

    print("\n=== 2B. Real-Fleet Shift with Disjoint Unlabeled Adaptation Pool & Post-Burn-In t >= 10 ===", flush=True)
    rows_real = []
    for ds_name, kind, cap in [("MIT", "battery", None), ("TJU", "battery", None), ("FD002", "cmapss", 125.0), ("FD004", "cmapss", 125.0)]:
        units = load_battery_dataset(RAW_ROOT, ds_name) if kind == "battery" else load_cmapss_dataset(RAW_ROOT, ds_name)[0]
        for c_rate in [0.40, 0.60]:
            for seed in [42, 43, 44, 45, 46]:
                rng_s = np.random.default_rng(seed * 101 + 7)
                n_u = len(units)
                Z_all = np.vstack([u.cond_vec for u in units])
                from sklearn.decomposition import PCA
                from sklearn.preprocessing import StandardScaler
                pc1 = PCA(n_components=1).fit_transform(StandardScaler().fit_transform(Z_all))[:, 0]
                pc1 = (pc1 - np.mean(pc1)) / max(float(np.std(pc1)), 1e-6)
                # Biased operating-regime split: high-PC1 units preferentially assigned to target domain
                p_tgt = 1.0 / (1.0 + np.exp(-2.0 * pc1))
                p_tgt = p_tgt / np.sum(p_tgt)
                n_te = max(16, int(round(0.28 * n_u)))
                te_idx = rng_s.choice(n_u, size=n_te, replace=False, p=p_tgt)
                rem_idx = np.array([i for i in range(n_u) if i not in set(te_idx.tolist())], dtype=int)
                rng_s.shuffle(rem_idx)
                n_tr = max(12, int(round(0.52 * len(rem_idx))))
                tr_u = [units[i] for i in rem_idx[:n_tr]]
                cal_u = [units[i] for i in rem_idx[n_tr:]]
                te_u_all = [units[i] for i in te_idx]

                tr_c = apply_industrial_censoring(tr_u, c_rate, mechanism="strong_covariate", seed=seed * 19 + 1, pilot_units=tr_u, pilot_seed=seed)
                cal_c = apply_industrial_censoring(cal_u, c_rate, mechanism="strong_covariate", seed=seed * 19 + 2, pilot_units=tr_u, pilot_seed=seed)
                tr_unc = [cu.base for cu in tr_c if cu.event == 1]
                cal_unc = [cu.base for cu in cal_c if cu.event == 1]
                if len(tr_unc) < 4 or len(cal_unc) < 4 or len(te_u_all) < 8:
                    continue

                train_mean_life = float(np.mean([u.total_life for u in tr_u]))
                tr_w, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10, use_cox=True)
                mdl = QuantileHGB(alpha=0.10, max_iter=140, max_depth=6, seed=seed).fit(tr_unc, unit_weights=tr_w)

                # Filter ALL calibration and evaluation bundles to post-burn-in cycles t >= 10 (zero lookahead of 10-cycle Z_k!)
                cb_unc = _filter_bundle_min_cycle(mdl.predict_units(cal_unc), 10.0)
                cb_all = _filter_bundle_min_cycle(mdl.predict_units([cu.truncated_record for cu in cal_c]), 10.0)

                tr_cyc_10 = np.concatenate([u.cycles[u.cycles >= 10.0] for u in tr_u])
                _, be = compute_causal_stage_bins(tr_cyc_10, None, 3)
                st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
                st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)

                Z_cal = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
                T_cal = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
                D_cal = np.array([cu.event for cu in cal_c], dtype=np.int64)
                fids = _make_stratified_folds(T_cal, D_cal, 5)

                # Disjoint 2-fold cross-rotation of target fleet: Pool A adapts -> Eval B; Pool B adapts -> Eval A!
                mid_t = len(te_u_all) // 2
                rotations = [(te_u_all[:mid_t], te_u_all[mid_t:]), (te_u_all[mid_t:], te_u_all[:mid_t])]
                rot_acc: Dict[str, List[Dict[str, float]]] = {}

                for rot_id, (te_adapt, te_eval) in enumerate(rotations):
                    Z_adapt = np.vstack([u.cond_vec for u in te_adapt])
                    te_b = _filter_bundle_min_cycle(mdl.predict_units(te_eval), 10.0)
                    st_te, _ = compute_causal_stage_bins(te_b.stage_proxy, be, 3)

                    w_hat = estimate_covariate_shift_weights(Z_cal, Z_adapt, n_folds=5, fold_ids=fids, seed=seed + rot_id)
                    w_ones = np.ones(len(cal_c), dtype=np.float64)

                    ql_wcc, qh_wcc, q1_wcc = calibrate_weighted_cc_unit_cqr(cal_c, cb_unc, w_hat, alpha=0.10)
                    ql_wip, qh_wip, q1_wip = calibrate_ipcw_shift_cp(cal_c, cb_unc, w_hat, alpha=0.10, censoring_model="cox")
                    ql_unw, qh_unw, q1_unw = calibrate_dr_survunit_stage_cp(
                        cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, censoring_model="cox", rul_cap=cap, unit_weights=w_ones,
                    )
                    ql_dr1, qh_dr1, q1_dr1 = calibrate_dr_survunit_stage_cp(
                        cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, censoring_model="cox", rul_cap=cap, unit_weights=w_hat,
                    )
                    ql_dr2_bw, qh_dr2_bw, q1_dr2_bw = calibrate_dr2_shift_stage_cp(
                        cal_c, cb_unc, cb_all, st_unc, st_all, Z_adapt, w_ones, alpha=0.10, censoring_model="cox", rul_cap=cap, m0_mode="kernel",
                    )
                    ql_dr2, qh_dr2, q1_dr2 = calibrate_dr2_shift_stage_cp(
                        cal_c, cb_unc, cb_all, st_unc, st_all, Z_adapt, w_hat, alpha=0.10, censoring_model="cox", rul_cap=cap, m0_mode="kernel",
                    )

                    m_preds = {
                        "Weighted-CP": (np.maximum(0.0, te_b.q_lo_2s - ql_wcc), te_b.q_hi_2s + qh_wcc, np.maximum(0.0, te_b.q_lo_1s - q1_wcc)),
                        "IPCW-Shift": (np.maximum(0.0, te_b.q_lo_2s - ql_wip), te_b.q_hi_2s + qh_wip, np.maximum(0.0, te_b.q_lo_1s - q1_wip)),
                        "DR-Unweighted (w=1)": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_unw, st_te)),
                            te_b.q_hi_2s + _apply_stage_map(qh_unw, st_te),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_unw, st_te)),
                        ),
                        "DR-SurvUnit-Shift (1st)": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr1, st_te)),
                            te_b.q_hi_2s + _apply_stage_map(qh_dr1, st_te),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr1, st_te)),
                        ),
                        "DR2-Shift (Misspec w=1)": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr2_bw, st_te)),
                            te_b.q_hi_2s + _apply_stage_map(qh_dr2_bw, st_te),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr2_bw, st_te)),
                        ),
                        "DR2-SurvUnit-Shift": (
                            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr2, st_te)),
                            te_b.q_hi_2s + _apply_stage_map(qh_dr2, st_te),
                            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr2, st_te)),
                        ),
                    }
                    for mn, (lo2, hi2, lo1) in m_preds.items():
                        hi2_c = np.maximum(lo2, hi2)
                        e2 = evaluate_intervals(te_b.y_true, lo2, hi2_c, te_b.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
                        e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
                        rot_acc.setdefault(mn, []).append({
                            "cov2": e2["unit_cov_mean"], "q10": e2["unit_cov_q10"],
                            "nw": e2["unit_norm_winkler_mean"], "cov1": e1["unit_cov_mean"], "np": e1["unit_norm_pinball_mean"],
                        })
                for mn, rlist in rot_acc.items():
                    rows_real.append({
                        "dataset": ds_name, "censor_rate": c_rate, "seed": seed, "method": mn,
                        "cov2_unit": float(np.mean([x["cov2"] for x in rlist])),
                        "cov2_q10": float(np.mean([x["q10"] for x in rlist])),
                        "norm_winkler2": float(np.mean([x["nw"] for x in rlist])),
                        "cov1_unit": float(np.mean([x["cov1"] for x in rlist])),
                        "norm_pinball1": float(np.mean([x["np"] for x in rlist])),
                    })
        print(f"  [RealShift {ds_name}] done", flush=True)
    df_real = pd.DataFrame(rows_real)
    df_real.to_csv(os.path.join(OUT_DIR, "v19_dr2_shift_real_indep.csv"), index=False)
    print(df_real.groupby(["censor_rate", "method"])[["cov2_unit", "cov2_q10", "norm_winkler2", "cov1_unit", "norm_pinball1"]].mean().round(4).to_string())


# ---------------------------------------------------------------------------
# 3. Leak-Free Analytical-Oracle MNAR Comparators, Audit Diagnostics, & MNAR CRC (Fixes 4.1, 4.2, M7, M8)
# ---------------------------------------------------------------------------
def run_mnar_comparators_and_audit_diagnostics(syn_only: bool = False):
    print("\n=== 3A. Exact Analytical-Oracle MNAR Study (Full-Support Positivity, Zero Test Leakage) ===", flush=True)
    rng_cal = np.random.default_rng(20262001)
    rng_eval = np.random.default_rng(90902001)
    rows_syn = []

    e_neg = np.arange(20, 86, dtype=np.float64)   # 66 integers in {20..85}
    e_pos = np.arange(45, 111, dtype=np.float64)  # 66 integers in {45..110}, max E = 110
    max_e = 110
    h_base = 0.012
    grid = np.linspace(0.0, 36.0, 181)
    Q = len(grid)

    def _cond_cdf_given_e(e_vec: np.ndarray) -> np.ndarray:
        # S = 0.15 * E + |N(0, 4^2)| => P(S <= q | E = e) = erf(max(q - 0.15*e, 0) / (4 * sqrt(2)))
        diff = np.maximum(grid[None, :] - 0.15 * e_vec[:, None], 0.0)
        return erf(diff / (4.0 * np.sqrt(2.0)))

    cdf_neg_e = _cond_cdf_given_e(e_neg)  # (66, Q)
    cdf_pos_e = _cond_cdf_given_e(e_pos)  # (66, Q)
    F_pop_true = 0.5 * cdf_neg_e.mean(axis=0) + 0.5 * cdf_pos_e.mean(axis=0)

    for gamma_true in [1.3, 1.6, 2.0]:
        h_neg = h_base / np.sqrt(gamma_true)
        h_pos = h_base * np.sqrt(gamma_true)
        # Verify full-support positivity: even worst-case class survival (1 - h_pos)^110 > 0.15 > eta = 0.10!
        min_class_surv = float((1.0 - h_pos) ** max_e)
        assert min_class_surv > 0.10, f"Positivity violated: {min_class_surv}"

        # Precompute EXACT analytical m*_obs(q | E > u, C >= u) for u = 0..max_e (ZERO Monte Carlo / test data!)
        m_oracle_table = np.ones((max_e + 1, Q), dtype=np.float64)
        gamma_eff_u = []
        g_obs_r = 1.0
        for u in range(0, max_e + 1):
            c_ge_neg = (1.0 - h_neg) ** max(u - 1, 0) if u >= 1 else 1.0
            c_ge_pos = (1.0 - h_pos) ** max(u - 1, 0) if u >= 1 else 1.0
            m_neg_mask = e_neg > float(u)
            m_pos_mask = e_pos > float(u)
            w_neg = 0.5 * c_ge_neg * (float(np.sum(m_neg_mask)) / len(e_neg))
            w_pos = 0.5 * c_ge_pos * (float(np.sum(m_pos_mask)) / len(e_pos))
            w_tot = w_neg + w_pos
            if w_tot > 0.0:
                num_q = np.zeros(Q, dtype=np.float64)
                if np.any(m_neg_mask):
                    num_q += 0.5 * c_ge_neg * (cdf_neg_e[m_neg_mask].sum(axis=0) / len(e_neg))
                if np.any(m_pos_mask):
                    num_q += 0.5 * c_ge_pos * (cdf_pos_e[m_pos_mask].sum(axis=0) / len(e_pos))
                m_oracle_table[u] = num_q / w_tot
                if u >= 1:
                    h_obs_u = (w_neg * h_neg + w_pos * h_pos) / w_tot
                    g_obs_r *= (1.0 - h_obs_u)
                    r_terms = [1.0]
                    if w_pos > 0.0:
                        r_terms.extend([h_pos / h_obs_u, h_obs_u / h_pos])
                    if w_neg > 0.0:
                        r_terms.extend([h_neg / h_obs_u, h_obs_u / h_neg])
                    gamma_eff_u.append(max(r_terms))
        gamma_eff_min = float(max(gamma_eff_u))
        assert g_obs_r > 0.10, f"Marginal G_obs_r({max_e}) = {g_obs_r} <= 0.10"

        for trial in range(200):
            K, K_te = 160, 5000
            # Stage 1: Draw ONLY calibration fleet (K=160) from rng_cal
            U_lat = rng_cal.choice([-1.0, 1.0], size=K)
            E = np.where(
                U_lat < 0,
                e_neg[rng_cal.integers(0, len(e_neg), size=K)],
                e_pos[rng_cal.integers(0, len(e_pos), size=K)],
            )
            h_unit = np.where(U_lat > 0, h_pos, h_neg)
            C = rng_cal.geometric(h_unit).astype(np.float64)
            T = np.minimum(E, C)
            D = (E <= C).astype(np.int64)
            S = 0.15 * E + np.abs(rng_cal.normal(0.0, 4.0, size=K))

            unc = D == 1
            if int(np.sum(unc)) < 10 or int(np.sum(D == 0)) < 5:
                continue
            ct, Gr = km_censoring_table(T, D)
            U_obs = np.zeros((K, Q), dtype=np.float64)
            U_obs[unc] = (S[unc, None] <= grid[None, :]).astype(np.float64)

            # Observable CAR plug-in donor regression m_hat vs exact analytical DGP m*_obs(q | E > u, C >= u)
            m_hat = np.zeros((K, len(ct), Q), dtype=np.float64)
            m_hat_T = np.zeros((K, Q), dtype=np.float64)
            m_true_obs = np.zeros((K, len(ct), Q), dtype=np.float64)
            m_true_T = np.zeros((K, Q), dtype=np.float64)
            for j, tj in enumerate(ct):
                don = unc & (T > tj)
                if not np.any(don):
                    don = unc
                m_hat[:, j, :] = U_obs[don].mean(axis=0, keepdims=True)
                u_int = min(max(int(round(tj)), 0), max_e)
                m_true_obs[:, j, :] = m_oracle_table[u_int][None, :]
            for k in range(K):
                tk_int = min(max(int(round(T[k])), 0), max_e)
                m_true_T[k] = m_oracle_table[tk_int]
                don_k = unc & (T > T[k])
                if not np.any(don_k):
                    don_k = unc
                m_hat_T[k] = U_obs[don_k].mean(axis=0)

            # Stage 2: Calibrate all thresholds strictly BEFORE drawing any test evaluation sample!
            q_naive, _, _ = calibrate_gamma_robust_dr(
                T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=1.0, point_estimator="aipcw", m_at_T=m_hat_T
            )
            q_lp_ora, _, pen_lp_ora = calibrate_gamma_robust_dr(
                T, D, U_obs, m_true_obs, ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="sharp_lp", point_estimator="aipcw", penalty_m=m_true_obs, m_at_T=m_true_T,
            )
            q_lp_eff, _, pen_lp_eff = calibrate_gamma_robust_dr(
                T, D, U_obs, m_true_obs, ct, Gr, grid, alpha=0.10, gamma=gamma_eff_min,
                bound_mode="sharp_lp", point_estimator="aipcw", penalty_m=m_true_obs, m_at_T=m_true_T,
            )
            q_hcap_ora, _, pen_hcap_ora = calibrate_gamma_robust_dr(
                T, D, U_obs, m_true_obs, ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="sharp_lp_hazard_cap", point_estimator="aipcw", penalty_m=m_true_obs, m_at_T=m_true_T,
            )
            q_lp, _, pen_lp = calibrate_gamma_robust_dr(
                T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="sharp_lp", point_estimator="aipcw", penalty_m=m_hat, m_at_T=m_hat_T,
            )
            q_mad, _, pen_mad = calibrate_gamma_robust_dr(
                T, D, U_obs, m_true_obs, ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="dr_centered", point_estimator="aipcw", penalty_m=m_true_obs, m_at_T=m_true_T,
            )
            q_wc05, _, pen_wc05 = calibrate_gamma_robust_dr(
                T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                mad_at_ctimes=np.full_like(m_hat, 0.50), bound_mode="dr_centered", point_estimator="aipcw", m_at_T=m_hat_T,
            )
            q_opt_free, _, pen_opt_free = calibrate_gamma_robust_dr(
                T, D, U_obs, np.zeros_like(m_hat), ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="outcome_free_opt", point_estimator="ipcw",
            )
            q_ip_m, _, pen_ipm = calibrate_gamma_robust_dr(
                T, D, U_obs, np.zeros_like(m_hat), ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="ipcw_uncentered_m", point_estimator="ipcw", penalty_m=m_true_obs,
            )
            q_ip_free, _, pen_free = calibrate_gamma_robust_dr(
                T, D, U_obs, np.zeros_like(m_hat), ct, Gr, grid, alpha=0.10, gamma=gamma_true,
                bound_mode="outcome_free_ipcw", point_estimator="ipcw",
            )

            # Retrospective 20% teardown audit proxy check
            cens_idx = np.where(D == 0)[0]
            n_aud = max(4, int(round(0.20 * len(cens_idx))))
            aud_idx = rng_cal.choice(cens_idx, size=min(n_aud, len(cens_idx)), replace=False)
            q_ref = q_naive if np.isfinite(q_naive) else float(grid[-1])
            idx_ref = min(int(np.searchsorted(grid, q_ref)), Q - 1)
            aud_viol = (S[aud_idx] > q_ref).astype(np.float64)
            obs_p = np.array([m_hat_T[k, idx_ref] for k in aud_idx])
            g_hat = estimate_teardown_gamma_audit(aud_viol, obs_p, conf_z=0.5, gamma_cap=2.5, car_sqrt_correction=True)
            g_hat_raw = estimate_teardown_gamma_audit(aud_viol, obs_p, conf_z=0.5, gamma_cap=2.5, car_sqrt_correction=False)
            q_aud_lp, _, pen_aud = calibrate_gamma_robust_dr(
                T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=g_hat,
                bound_mode="sharp_lp", point_estimator="aipcw", penalty_m=m_hat, m_at_T=m_hat_T,
            )

            # Stage 3: ONLY NOW draw fresh independent evaluation sample S_te (K_te=5000) from separate rng_eval!
            U_te = rng_eval.choice([-1.0, 1.0], size=K_te)
            E_te = np.where(
                U_te < 0,
                e_neg[rng_eval.integers(0, len(e_neg), size=K_te)],
                e_pos[rng_eval.integers(0, len(e_pos), size=K_te)],
            )
            S_te = 0.15 * E_te + np.abs(rng_eval.normal(0.0, 4.0, size=K_te))

            for m_nm, qv, pvec in [
                ("Naive CAR (Gamma=1)", q_naive, np.zeros(Q)),
                ("Sharp-LP Gamma-DR (Oracle m*)", q_lp_ora, pen_lp_ora),
                ("Sharp-LP Gamma-DR (at Gamma*_eff)", q_lp_eff, pen_lp_eff),
                ("HazardCap-LP Gamma-DR (Oracle m*)", q_hcap_ora, pen_hcap_ora),
                ("Sharp-LP Gamma-DR (Plug-in m)", q_lp, pen_lp),
                ("Centered-MAD Gamma-DR (Oracle m*)", q_mad, pen_mad),
                ("DistFree v<=1/2 Gamma-DR", q_wc05, pen_wc05),
                ("Relaxed-Opt (Gamma-1)/(Gamma+1) IPCW", q_opt_free, pen_opt_free),
                ("Uncentered-m Gamma-IPCW", q_ip_m, pen_ipm),
                ("Outcome-Free Gamma-IPCW", q_ip_free, pen_free),
                ("Retrospective-Audit Sharp-LP", q_aud_lp, pen_aud),
            ]:
                if np.isfinite(qv):
                    idx_q = min(int(np.searchsorted(grid, qv)), Q - 1)
                    pop_cov = float(F_pop_true[idx_q])
                else:
                    pop_cov = 1.0
                rows_syn.append({
                    "gamma_true": gamma_true,
                    "gamma_eff_min": gamma_eff_min,
                    "trial": trial,
                    "method": m_nm,
                    "coverage": float(np.mean(S_te <= qv)),
                    "pop_coverage": pop_cov,
                    "is_inf": int(not np.isfinite(qv)),
                    "finite_q_hat": float(qv) if np.isfinite(qv) else np.nan,
                    "pen_at_q90": float(pvec[idx_ref]),
                    "gamma_hat_sqrt": g_hat,
                    "gamma_hat_raw": g_hat_raw,
                    "underest_sqrt": int(g_hat < gamma_true),
                    "underest_raw": int(g_hat_raw < gamma_true),
                    "underest_eff_sqrt": int(g_hat < gamma_eff_min),
                    "underest_eff_raw": int(g_hat_raw < gamma_eff_min),
                })

    df_syn = pd.DataFrame(rows_syn)
    df_syn.to_csv(os.path.join(OUT_DIR, "v19_mnar_comparators.csv"), index=False)
    print(df_syn.groupby(["gamma_true", "method"])[["coverage", "pop_coverage", "is_inf", "finite_q_hat", "pen_at_q90", "underest_sqrt", "underest_eff_sqrt"]].mean().round(4).to_string())
    if syn_only:
        return

    print("\n=== 3B. Real-Fleet MNAR Maintenance Lead-Time Sweep with True Single-Split Max & WC-PO-CRC ===", flush=True)
    rows_gcrc = []
    for ds_name, kind in [("MIT", "battery"), ("TJU", "battery"), ("FD001", "cmapss"), ("FD004", "cmapss")]:
        units = load_battery_dataset(RAW_ROOT, ds_name) if kind == "battery" else load_cmapss_dataset(RAW_ROOT, ds_name)[0]
        for seed in [42, 43, 44, 45, 46]:
            tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=seed)
            tr_c = apply_industrial_censoring(tr_u, 0.40, mechanism="informative_state", seed=seed * 23 + 1, pilot_units=tr_u, pilot_seed=seed)
            # Keep raw `cal_u` ONLY for simulating retrospective destructive teardown on 20% audited subset!
            cal_c = apply_industrial_censoring(cal_u, 0.40, mechanism="informative_state", seed=seed * 23 + 2, pilot_units=tr_u, strip_hidden_labels=True, pilot_seed=seed)
            tr_unc = [cu.base for cu in tr_c if cu.event == 1]
            cal_unc = [cu.base for cu in cal_c if cu.event == 1]
            if len(tr_unc) < 4 or len(cal_unc) < 4:
                continue
            tr_w, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10, use_cox=True)
            mdl = QuantileHGB(alpha=0.10, max_iter=140, max_depth=6, seed=seed).fit(tr_unc, unit_weights=tr_w)
            cb_unc = mdl.predict_units(cal_unc)
            cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
            te_b = mdl.predict_units(te_u)

            # Retrospective 20% destructive teardown proxy gamma_hat
            D_cal = np.array([cu.event for cu in cal_c], dtype=np.int64)
            cens_idx = np.where(D_cal == 0)[0]
            rng_a = np.random.default_rng(seed * 97 + 7)
            aud_idx = rng_a.choice(cens_idx, size=min(max(3, int(round(0.20 * len(cens_idx)))), len(cens_idx)), replace=False)
            aud_true_units = [cal_u[int(k)] for k in aud_idx]
            cb_aud = mdl.predict_units(aud_true_units)
            s_unc_1s = cb_unc.q_lo_1s - cb_unc.y_true
            q_ref = float(np.quantile(s_unc_1s, 0.90))
            aud_viol = [float(np.mean((cb_aud.q_lo_1s[cb_aud.unit_ids == u.unit_id] - cb_aud.y_true[cb_aud.unit_ids == u.unit_id]) > q_ref)) for u in aud_true_units]
            gamma_hat = estimate_teardown_gamma_audit(np.array(aud_viol), np.full(len(aud_viol), 0.90), conf_z=0.5, gamma_cap=2.5)

            cal_phys_uid = {u.unit_id: u.physical_rul() for u in cal_unc}
            cal_lbs_uid = {
                cu.base.unit_id: (cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id] if cu.event == 1 else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id])
                for cu in cal_c
            }
            te_phys_ruls = [u.physical_rul() for u in te_u]
            te_lbs = [te_b.q_lo_1s[te_b.unit_ids == u.unit_id] for u in te_u]

            for lead_t in [5.0, 10.0, 15.0, 20.0]:
                lam_wc = calibrate_worstcase_po_crc(cal_c, cal_phys_uid, cal_lbs_uid, alpha_risk=0.05, lead_time=lead_t)
                lam_g1 = calibrate_dr_survunit_crc(cal_c, cal_phys_uid, cal_lbs_uid, alpha_risk=0.05, lead_time=lead_t, censoring_model="dyn_cox", gamma_mnar=1.0)
                lam_aud = calibrate_dr_survunit_crc(cal_c, cal_phys_uid, cal_lbs_uid, alpha_risk=0.05, lead_time=lead_t, censoring_model="dyn_cox", gamma_mnar=gamma_hat, mnar_bound_mode="sharp_lp")
                lam_g15 = calibrate_dr_survunit_crc(cal_c, cal_phys_uid, cal_lbs_uid, alpha_risk=0.05, lead_time=lead_t, censoring_model="dyn_cox", gamma_mnar=1.5, mnar_bound_mode="sharp_lp")
                lam_g20 = calibrate_dr_survunit_crc(cal_c, cal_phys_uid, cal_lbs_uid, alpha_risk=0.05, lead_time=lead_t, censoring_model="dyn_cox", gamma_mnar=2.0, mnar_bound_mode="sharp_lp")

                for p_nm, lam_v in [
                    ("WC-PO-CRC (Exchangeable)", lam_wc),
                    ("DR-CRC (Gamma=1.0 CAR)", lam_g1),
                    ("Gamma-DR-CRC (Retrospective 20% Cal-RUL Proxy)", lam_aud),
                    ("Gamma-DR-CRC (Gamma=1.5)", lam_g15),
                    ("Gamma-DR-CRC (Gamma=2.0)", lam_g20),
                ]:
                    mr = evaluate_maintenance_fleet(te_phys_ruls, te_lbs, lam_v, lead_time=lead_t)
                    aop = compute_operational_availability(mr.mean_useful_cycles, mr.failure_rate, downtime_preventive=1.0, downtime_failure=25.0)
                    rows_gcrc.append({
                        "dataset": ds_name, "seed": seed, "lead_time": lead_t, "policy": p_nm,
                        "gamma_hat": gamma_hat, "lambda_hat": mr.lambda_hat,
                        "is_cycle1_inf": int(not np.isfinite(lam_v)),
                        "actual_cycle1_rate": mr.actual_cycle1_rate,
                        "failure_rate": mr.failure_rate,
                        "exceeds_005": int(mr.failure_rate > 0.05 + 1e-12),
                        "cost_rate_100": mr.cost_rate_100,
                        "mean_wasted_rul": mr.mean_wasted_rul,
                        "op_availability": aop,
                    })
    df_gcrc = pd.DataFrame(rows_gcrc)
    df_gcrc.to_csv(os.path.join(OUT_DIR, "v19_gamma_crc.csv"), index=False)
    g_agg = df_gcrc.groupby("policy").agg(
        fail_mean=("failure_rate", "mean"),
        max_lead_mean=("failure_rate", lambda s: float(df_gcrc.loc[s.index].groupby("lead_time")["failure_rate"].mean().max())),
        worst_single_split=("failure_rate", "max"),
        splits_exceed_of_80=("exceeds_005", "sum"),
        cr100_mean=("cost_rate_100", "mean"),
        waste_mean=("mean_wasted_rul", "mean"),
        aop_mean=("op_availability", "mean"),
    )
    print(g_agg.round(4).to_string())


# ---------------------------------------------------------------------------
# 4. Pilot-Frozen Stress Censoring Regimes & Landmark Diagnostics (Theorem 8)
# ---------------------------------------------------------------------------
def _run_stress_single_task(task):
    ds_name, units, cap, regime_lbl, mech, c_rate = task
    rows_stress, rows_lm = [], []
    if True:
        if True:
            for seed in [42, 43, 44, 45, 46]:
                tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=seed)
                tr_c = apply_industrial_censoring(tr_u, c_rate, mechanism=mech, seed=seed * 29 + 1, pilot_units=tr_u, pilot_seed=seed)
                cal_c = apply_industrial_censoring(cal_u, c_rate, mechanism=mech, seed=seed * 29 + 2, pilot_units=tr_u, pilot_seed=seed)
                tr_unc = [cu.base for cu in tr_c if cu.event == 1]
                cal_unc = [cu.base for cu in cal_c if cu.event == 1]
                if len(tr_unc) < 4 or len(cal_unc) < 4:
                    continue
                train_mean_life = float(np.mean([u.total_life for u in tr_u]))
                tr_w, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10, use_cox=True)
                cal_w_cox, _, _ = compute_unit_ipcw_weights(cal_c, eta_floor=0.10, use_cox=True)
                u_eq = {u.unit_id: 1.0 for u in cal_unc}

                mdl = QuantileHGB(alpha=0.10, max_iter=140, max_depth=6, seed=seed).fit(tr_unc, unit_weights=tr_w)
                cb_unc = mdl.predict_units(cal_unc)
                cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
                te_b = mdl.predict_units(te_u)

                tr_cyc = np.concatenate([u.cycles for u in tr_u])
                _, be = compute_causal_stage_bins(tr_cyc, None, 3)
                st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
                st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)
                st_te, _ = compute_causal_stage_bins(te_b.stage_proxy, be, 3)

                s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
                s_1s = cb_unc.q_lo_1s - cb_unc.y_true

                q2_p = conformal_quantile(s_sym, 0.10); q1_p = conformal_quantile(s_1s, 0.10)
                q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, u_eq, 0.10, finite_fallback=True)
                q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, u_eq, 0.10, finite_fallback=True)
                q2_ac, q1_ac = calibrate_adaptive_csa(cal_c, cb_unc, alpha=0.10, use_cox=True)
                q2_cw, q1_cw = calibrate_cell_weighted_cp(cb_unc, alpha=0.10)
                q2_ip, q1_ip = (
                    calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, cal_w_cox, 0.10, finite_fallback=True),
                    calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, cal_w_cox, 0.10, finite_fallback=True),
                )
                preds = {
                    "Pooled-CQR": (np.maximum(0.0, te_b.q_lo_2s - q2_p), te_b.q_hi_2s + q2_p, np.maximum(0.0, te_b.q_lo_1s - q1_p)),
                    "CC-Unit-CQR": (np.maximum(0.0, te_b.q_lo_2s - q2_cc), te_b.q_hi_2s + q2_cc, np.maximum(0.0, te_b.q_lo_1s - q1_cc)),
                    "Adaptive-CSA": (np.maximum(0.0, te_b.q_lo_2s - q2_ac), te_b.q_hi_2s + q2_ac, np.maximum(0.0, te_b.q_lo_1s - q1_ac)),
                    "Cell-Weighted-CP": (np.maximum(0.0, te_b.q_lo_2s - q2_cw), te_b.q_hi_2s + q2_cw, np.maximum(0.0, te_b.q_lo_1s - q1_cw)),
                    "Sim-CP": calibrate_similarity_cp(cal_unc, cb_unc, te_u, te_b, alpha=0.10),
                    "IPCW-Cox": (np.maximum(0.0, te_b.q_lo_2s - q2_ip), te_b.q_hi_2s + q2_ip, np.maximum(0.0, te_b.q_lo_1s - q1_ip)),
                }
                for cm_k, m_l in [("km", "DR-SurvUnit-KM"), ("cox", "DR-SurvUnit-Cox"), ("dyn_cox", "DR-SurvUnit-DynCox")]:
                    ql, qh, q1 = calibrate_dr_survunit_stage_cp(
                        cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, eta=0.10, censoring_model=cm_k, rul_cap=cap,
                    )
                    lo = np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql, st_te))
                    preds[m_l] = (lo, np.maximum(lo, te_b.q_hi_2s + _apply_stage_map(qh, st_te)), np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1, st_te)))

                realized = float(np.mean([cu.event == 0 for cu in cal_c]))
                for mn, (lo2, hi2, lo1) in preds.items():
                    e2 = evaluate_intervals(te_b.y_true, lo2, hi2, te_b.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
                    e1 = evaluate_one_sided(te_b.y_true, lo1, te_b.unit_ids, st_te, alpha=0.10, mean_life=train_mean_life)
                    rows_stress.append({
                        "dataset": ds_name, "regime": regime_lbl, "realized_cens": realized, "seed": seed, "method": mn,
                        "cov2_unit": e2["unit_cov_mean"], "cov2_q10": e2["unit_cov_q10"],
                        "winkler2": e2["unit_winkler_mean"], "norm_winkler2": e2["unit_norm_winkler_mean"],
                        "cov1_unit": e1["unit_cov_mean"], "norm_pinball1": e1["unit_norm_pinball_mean"],
                    })

                # Also run fixed-training-milestone Landmarks at Cov-60% (integer milestones fixed on tr_u, NOT cal_c!)
                if regime_lbl == "Cov-60%":
                    tr_lifes = np.array([u.total_life for u in tr_u], dtype=np.float64)
                    for q_lbl, q_pct in [("Q25", 0.25), ("Q50", 0.50), ("Q75", 0.75)]:
                        t0_fixed = int(np.floor(float(np.quantile(tr_lifes, q_pct))))
                        te_surv = [u for u in te_u if u.total_life > float(t0_fixed)]
                        if len(te_surv) < 3:
                            continue
                        te_lm_b = _filter_bundle_gt_cycle(mdl.predict_units(te_surv), t0_fixed)
                        if len(te_lm_b.y_true) == 0:
                            continue
                        diag_lm: Dict = {}
                        ql_lm, qh_lm, q1_lm = calibrate_dr_survunit_landmark(
                            cal_c, cb_unc, cb_all, t0=float(t0_fixed), alpha=0.10, censoring_model="cox",
                            rul_cap=cap, diagnostics_out=diag_lm,
                        )
                        # CC & IPCW landmark baselines on uncensored survivors with strict mask `cycles > t0_fixed`
                        m_u_lm = cb_unc.cycles > float(t0_fixed)
                        if np.any(m_u_lm):
                            s_sym_lm = np.maximum(cb_unc.q_lo_2s[m_u_lm] - cb_unc.y_true[m_u_lm], cb_unc.y_true[m_u_lm] - cb_unc.q_hi_2s[m_u_lm])
                            s_1s_lm = cb_unc.q_lo_1s[m_u_lm] - cb_unc.y_true[m_u_lm]
                            q2_cc_lm = calibrate_ipcw_unit_cp(s_sym_lm, cb_unc.unit_ids[m_u_lm], u_eq, 0.10, finite_fallback=True)
                            q1_cc_lm = calibrate_ipcw_unit_cp(s_1s_lm, cb_unc.unit_ids[m_u_lm], u_eq, 0.10, finite_fallback=True)
                            q2_ip_lm = calibrate_ipcw_unit_cp(s_sym_lm, cb_unc.unit_ids[m_u_lm], cal_w_cox, 0.10, finite_fallback=True)
                            q1_ip_lm = calibrate_ipcw_unit_cp(s_1s_lm, cb_unc.unit_ids[m_u_lm], cal_w_cox, 0.10, finite_fallback=True)
                        else:
                            q2_cc_lm, q1_cc_lm, q2_ip_lm, q1_ip_lm = q2_cc, q1_cc, q2_ip, q1_ip

                        lm_preds = {
                            "CC-Landmark": (np.maximum(0.0, te_lm_b.q_lo_2s - q2_cc_lm), te_lm_b.q_hi_2s + q2_cc_lm, np.maximum(0.0, te_lm_b.q_lo_1s - q1_cc_lm)),
                            "IPCW-Landmark": (np.maximum(0.0, te_lm_b.q_lo_2s - q2_ip_lm), te_lm_b.q_hi_2s + q2_ip_lm, np.maximum(0.0, te_lm_b.q_lo_1s - q1_ip_lm)),
                            "DR-SurvUnit-Landmark": (
                                np.maximum(0.0, te_lm_b.q_lo_2s - ql_lm),
                                np.maximum(np.maximum(0.0, te_lm_b.q_lo_2s - ql_lm), te_lm_b.q_hi_2s + qh_lm),
                                np.maximum(0.0, te_lm_b.q_lo_1s - q1_lm),
                            ),
                        }
                        fb_used = int(any(bool(v) for v in diag_lm.values()))
                        for lm_nm, (llo2, lhi2, llo1) in lm_preds.items():
                            le2 = evaluate_intervals(te_lm_b.y_true, llo2, lhi2, te_lm_b.unit_ids, alpha=0.10, mean_life=train_mean_life)
                            le1 = evaluate_one_sided(te_lm_b.y_true, llo1, te_lm_b.unit_ids, alpha=0.10, mean_life=train_mean_life)
                            rows_lm.append({
                                "dataset": ds_name, "seed": seed, "landmark": q_lbl, "t0_fixed": t0_fixed,
                                "method": lm_nm, "global_fallback_used": fb_used if lm_nm == "DR-SurvUnit-Landmark" else 0,
                                "cov2_unit": le2["unit_cov_mean"], "norm_winkler2": le2["unit_norm_winkler_mean"],
                                "cov1_unit": le1["unit_cov_mean"], "norm_pinball1": le1["unit_norm_pinball_mean"],
                            })
    print(f"  [Stress {ds_name} {regime_lbl}] done", flush=True)
    return rows_stress, rows_lm


def run_stress_censoring_and_landmarks(max_workers: Optional[int] = None):
    print("\n=== 4. Pilot-Frozen Stress Censoring (Cov-40/60/70, CAR-40/60, CompRisk-60, Inf-40) & Landmarks ===", flush=True)
    regimes = [
        ("Cov-40%", "strong_covariate", 0.40),
        ("Cov-60%", "strong_covariate", 0.60),
        ("Cov-70%", "strong_covariate", 0.70),
        ("CAR-40%", "dynamic_health_car", 0.40),
        ("CAR-60%", "dynamic_health_car", 0.60),
        ("CompRisk-60%", "competing_risks", 0.60),
        ("Inf-40%", "informative_state", 0.40),
    ]
    tasks = []
    for ds_name, kind, cap in [("MIT", "battery", None), ("TJU", "battery", None), ("FD002", "cmapss", 125.0), ("FD004", "cmapss", 125.0)]:
        units = load_battery_dataset(RAW_ROOT, ds_name) if kind == "battery" else load_cmapss_dataset(RAW_ROOT, ds_name)[0]
        for regime_lbl, mech, c_rate in regimes:
            tasks.append((ds_name, units, cap, regime_lbl, mech, c_rate))
    rows_stress, rows_lm = [], []
    default_w = min(len(tasks), max(1, (os.cpu_count() or 4) // 2))
    n_w = max(1, min(len(tasks), int(max_workers))) if max_workers is not None else default_w
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for rs, rl in ex.map(_run_stress_single_task, tasks):
            rows_stress.extend(rs)
            rows_lm.extend(rl)

    df_stress = pd.DataFrame(rows_stress)
    df_lm = pd.DataFrame(rows_lm)
    df_stress.to_csv(os.path.join(OUT_DIR, "v19_stress_censoring.csv"), index=False)
    df_lm.to_csv(os.path.join(OUT_DIR, "v19_dynamic_landmark.csv"), index=False)
    print(df_stress[df_stress["regime"].isin(["Cov-60%", "Cov-70%", "CAR-60%", "CompRisk-60%"])].groupby(["regime", "method"])[["cov2_unit", "norm_winkler2", "cov1_unit"]].mean().round(4).to_string())
    print("\n--- Fixed-Training-Milestone Landmarks @ Cov-60% ---")
    print(df_lm.groupby(["landmark", "method"])[["cov2_unit", "norm_winkler2", "cov1_unit", "global_fallback_used"]].mean().round(4).to_string())


if __name__ == "__main__":
    t_start = time.time()
    parser = argparse.ArgumentParser(description="SurvUnit Part 2: Isolated Native C-MAPSS, Shift, MNAR & Stress")
    parser.add_argument("section", nargs="?", default="all", choices=["all", "native", "shift", "mnar", "mnar_syn", "stress"])
    parser.add_argument("--section", dest="sec_opt", default=None, choices=["all", "native", "shift", "mnar", "mnar_syn", "stress"])
    parser.add_argument("--workers", type=int, default=None, help="Maximum parallel worker processes for stress/landmark tasks")
    args = parser.parse_args()
    sec = args.sec_opt if args.sec_opt is not None else args.section
    if sec == "mnar_syn":
        run_mnar_comparators_and_audit_diagnostics(syn_only=True)
    elif sec == "native":
        run_native_isolated_cmapss(max_workers=args.workers)
    elif sec == "shift":
        run_shift_exact_2x2_and_real_indep()
    elif sec == "mnar":
        run_mnar_comparators_and_audit_diagnostics()
    elif sec == "stress":
        run_stress_censoring_and_landmarks(max_workers=args.workers)
    else:
        # Execute top-level modules sequentially so ProcessPoolExecutors never nest!
        run_native_isolated_cmapss(max_workers=args.workers)
        run_shift_exact_2x2_and_real_indep()
        run_mnar_comparators_and_audit_diagnostics()
        run_stress_censoring_and_landmarks(max_workers=args.workers)
    print(f"\n=== ALL PART 2 EXPERIMENTS COMPLETE in {time.time() - t_start:.1f}s ===", flush=True)
