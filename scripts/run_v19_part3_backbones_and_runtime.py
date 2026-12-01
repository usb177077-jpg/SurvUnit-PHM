"""Part 3 Benchmark Runner: Pilot-Frozen Multi-Backbone Validation & Split Latency Benchmark.

Applies identical pilot-frozen censoring (`pilot_units=tr_u, strip_hidden_labels=True`) and
predetermined training-split stage bins (`bin_edges_tr`), and explicitly separates single-step
raw-sensor-to-interval online latency, batch-amortized throughput, and post-backbone conformal
lookup latency.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import time
import warnings
from typing import Dict, List, Optional

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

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
    attach_cmapss_isolated_eval_labels,
    featurize_single_step_raw,
    load_battery_dataset,
    load_cmapss_dataset,
    load_cmapss_official_unlabeled,
    split_units,
)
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
    calibrate_worstcase_po_crc,
    compute_causal_stage_bins,
    compute_unit_ipcw_weights,
    conformal_quantile,
    evaluate_intervals,
    evaluate_one_sided,
)


def _apply_stage_map(qmap: Dict[int, float], stages: np.ndarray) -> np.ndarray:
    return np.array([qmap.get(int(g), qmap[-1]) for g in stages], dtype=np.float64)


def _build_backbone(bb_name: str, seed: int):
    if bb_name == "Quantile-HGB":
        return QuantileHGB(alpha=0.10, max_iter=150, max_depth=6, seed=seed)
    if bb_name == "Deep-Ensemble-MLP":
        return DeepEnsembleMLP(alpha=0.10, n_members=5, hidden=64, epochs=25, seed=seed)
    if bb_name == "1D-CNN-GRU":
        return CNNGRUQuantile(alpha=0.10, window=30, hidden=48, epochs=18, seed=seed)
    if bb_name == "BiLSTM-Attn":
        return BiLSTMQuantile(alpha=0.10, window=30, hidden=40, epochs=18, seed=seed)
    raise ValueError(bb_name)


def _run_bb_task(task):
    ds_name, domain, bb_name, seed = task
    alpha = 0.10
    c_rate = 0.40
    if domain == "cmapss":
        # Stage 1: Load train + unlabeled official test WITHOUT opening RUL_{fd}.txt!
        tr_all, official_te_unlab, eval_pos = load_cmapss_official_unlabeled(RAW_ROOT, ds_name)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr_all))
        n_tr = int(round(0.55 * len(tr_all)))
        tr_u = [tr_all[i] for i in perm[:n_tr]]
        cal_u = [tr_all[i] for i in perm[n_tr:]]
        te_u_pred = official_te_unlab
        cap = 125.0
    else:
        units = load_battery_dataset(RAW_ROOT, ds_name)
        tr_u, cal_u, te_u_pred = split_units(units, 0.40, 0.35, seed=seed)
        eval_pos = []
        cap = None

    tr_c = apply_industrial_censoring(tr_u, c_rate, seed=seed * 37 + 1, pilot_units=tr_u, strip_hidden_labels=True, pilot_seed=seed)
    cal_c = apply_industrial_censoring(cal_u, c_rate, seed=seed * 37 + 2, pilot_units=tr_u, strip_hidden_labels=True, pilot_seed=seed)
    tr_unc = [cu.base for cu in tr_c if cu.event == 1]
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    train_mean_life = float(np.mean([u.total_life for u in tr_u]))

    tr_w, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10)
    cal_w, _, _ = compute_unit_ipcw_weights(cal_c, eta_floor=0.10)
    u_eq = {u.unit_id: 1.0 for u in cal_unc}

    mdl = _build_backbone(bb_name, seed).fit(tr_unc, unit_weights=tr_w)
    cb_unc = mdl.predict_units(cal_unc)
    cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])
    te_b = mdl.predict_units(te_u_pred)

    tr_cyc = np.concatenate([cu.truncated_record.cycles for cu in tr_c])
    _, be = compute_causal_stage_bins(tr_cyc, None, 3)
    st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
    st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)
    st_te, _ = compute_causal_stage_bins(te_b.stage_proxy, be, 3)

    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true
    q2_p = conformal_quantile(s_sym, alpha)
    q1_p = conformal_quantile(s_1s, alpha)
    q2_cc = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True)
    q1_cc = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True)
    ql_ip, qh_ip = calibrate_asymmetric_survunit(
        cb_unc.y_true, cb_unc.q_lo_2s, cb_unc.q_hi_2s, cb_unc.unit_ids, st_unc, cal_w, alpha=alpha, min_units_per_bin=8,
    )
    q1_ip = calibrate_survunit_stage_cp(s_1s, cb_unc.unit_ids, st_unc, cal_w, alpha, min_units_per_bin=8, finite_fallback=True)
    ql_dr, qh_dr, q1_dr = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_unc, st_all, alpha=alpha, eta=0.10, censoring_model="km", rul_cap=cap,
    )

    preds = {
        "Native Quantile": (te_b.q_lo_2s, te_b.q_hi_2s, te_b.q_lo_1s),
        "Pooled-CQR": (np.maximum(0.0, te_b.q_lo_2s - q2_p), te_b.q_hi_2s + q2_p, np.maximum(0.0, te_b.q_lo_1s - q1_p)),
        "CC-Unit-CQR": (np.maximum(0.0, te_b.q_lo_2s - q2_cc), te_b.q_hi_2s + q2_cc, np.maximum(0.0, te_b.q_lo_1s - q1_cc)),
        "IPCW-SurvUnit": (
            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_ip, st_te)),
            te_b.q_hi_2s + _apply_stage_map(qh_ip, st_te),
            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_ip, st_te)),
        ),
        "DR-SurvUnit-CP": (
            np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, st_te)),
            np.maximum(np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_dr, st_te)), te_b.q_hi_2s + _apply_stage_map(qh_dr, st_te)),
            np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_dr, st_te)),
        ),
    }

    if domain == "cmapss":
        # Stage 2: Open RUL_{fd}.txt strictly AFTER all calibrators & interval predictions are frozen!
        te_u_lab = attach_cmapss_isolated_eval_labels(RAW_ROOT, ds_name, eval_pos, te_u_pred, rul_cap=125.0)
        y_eval_all = np.concatenate([u.rul for u in te_u_lab])
        fin_idx = np.array([int(np.where(te_b.unit_ids == u.unit_id)[0][-1]) for u in te_u_lab], dtype=np.int64)
    else:
        te_u_lab = te_u_pred
        y_eval_all = te_b.y_true
        fin_idx = np.arange(len(te_b.y_true), dtype=np.int64)

    rows = []
    for mn, (lo2, hi2, lo1) in preds.items():
        e2 = evaluate_intervals(y_eval_all[fin_idx], lo2[fin_idx], hi2[fin_idx], te_b.unit_ids[fin_idx], alpha=alpha, mean_life=train_mean_life)
        e1 = evaluate_one_sided(y_eval_all[fin_idx], lo1[fin_idx], te_b.unit_ids[fin_idx], alpha=alpha, mean_life=train_mean_life)
        rows.append({
            "domain": domain, "dataset": ds_name, "backbone": bb_name, "seed": seed, "method": mn,
            "n_eval_units": len(te_u_lab),
            "cov2": e2["unit_cov_mean"], "winkler2": e2["unit_winkler_mean"], "norm_winkler2": e2["unit_norm_winkler_mean"],
            "cov1": e1["unit_cov_mean"], "pinball1": e1["unit_pinball_mean"],
        })
    return rows


def run_runtime_split_benchmark():
    rows_rt = []
    for ds_name, kind, cap in [("MIT", "battery", None), ("TJU", "battery", None), ("FD001", "cmapss", 125.0), ("FD004", "cmapss", 125.0)]:
        units = load_battery_dataset(RAW_ROOT, ds_name) if kind == "battery" else load_cmapss_dataset(RAW_ROOT, ds_name)[0]
        tr_u, cal_u, te_u = split_units(units, 0.40, 0.35, seed=42)
        tr_c = apply_industrial_censoring(tr_u, 0.40, seed=42 * 37 + 1, pilot_units=tr_u, strip_hidden_labels=True, pilot_seed=42)
        cal_c = apply_industrial_censoring(cal_u, 0.40, seed=42 * 37 + 2, pilot_units=tr_u, strip_hidden_labels=True, pilot_seed=42)
        tr_unc = [cu.base for cu in tr_c if cu.event == 1]
        cal_unc = [cu.base for cu in cal_c if cu.event == 1]
        tr_w, _, _ = compute_unit_ipcw_weights(tr_c, eta_floor=0.10)
        mdl = QuantileHGB(alpha=0.10, max_iter=150, max_depth=6, seed=42).fit(tr_unc, unit_weights=tr_w)
        cb_unc = mdl.predict_units(cal_unc)
        cb_all = mdl.predict_units([cu.truncated_record for cu in cal_c])

        tr_cyc = np.concatenate([cu.truncated_record.cycles for cu in tr_c])
        _, be = compute_causal_stage_bins(tr_cyc, None, 3)
        assert len(be) == 2, f"Expected 2 internal stage edges for G=3, got {be}"
        st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, be, 3)
        st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, be, 3)

        Z_cal = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
        T_cal = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
        D_cal = np.array([cu.event for cu in cal_c], dtype=np.int64)

        t0 = time.perf_counter()
        for _ in range(5):
            CoxCensoringModel(l2_reg=2.0).fit(T_cal, D_cal, Z_cal)
        ms_cox = (time.perf_counter() - t0) * 1000.0 / 5.0

        dyn_seqs = []
        cyc_seqs = []
        for cu in cal_c:
            m_u = cb_all.unit_ids == cu.base.unit_id
            cyc_u = cb_all.cycles[m_u]
            yp_u = cb_all.y_point[m_u]
            idx_hi = np.clip(np.searchsorted(cu.truncated_record.cycles, cyc_u), 0, len(cu.truncated_record.hi) - 1)
            dyn_seqs.append(np.column_stack([cu.truncated_record.hi[idx_hi], yp_u]))
            cyc_seqs.append(cyc_u)
        t0 = time.perf_counter()
        for _ in range(5):
            DynamicCoxCensoringModel().fit(T_cal, D_cal, dyn_seqs, Z_cal, cyc_seqs=cyc_seqs)
        ms_dyncox = (time.perf_counter() - t0) * 1000.0 / 5.0

        t0 = time.perf_counter()
        ql_rf, qh_rf, q1_rf = calibrate_dr_survunit_stage_cp(
            cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, censoring_model="km", rul_cap=cap, outcome_model="rf_prox",
        )
        ms_drrf = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        calibrate_dr_survunit_stage_cp(
            cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, censoring_model="km", rul_cap=cap, outcome_model="kernel",
        )
        ms_drrbf = (time.perf_counter() - t0) * 1000.0

        cal_phys = {u.unit_id: u.physical_rul() for u in cal_unc}
        cal_lbs = {
            cu.base.unit_id: (cb_unc.q_lo_1s[cb_unc.unit_ids == cu.base.unit_id] if cu.event == 1 else cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id])
            for cu in cal_c
        }
        t0 = time.perf_counter()
        calibrate_worstcase_po_crc(cal_c, cal_phys, cal_lbs, alpha_risk=0.05, lead_time=10.0)
        ms_wc = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        calibrate_dr_survunit_crc(cal_c, cal_phys, cal_lbs, alpha_risk=0.05, lead_time=10.0, censoring_model="km")
        ms_crc = (time.perf_counter() - t0) * 1000.0

        # 1. Batch-amortized prediction throughput (us/cycle across stacked pre-featurized test fleet)
        n_te_cyc = sum(len(u.cycles) for u in te_u)
        t0 = time.perf_counter()
        for _ in range(20):
            te_b = mdl.predict_units(te_u)
        us_batch_amortized = (time.perf_counter() - t0) * 1e6 / (20.0 * n_te_cyc)

        # 2. Post-backbone 3-stage conformal lookup (verified non-empty 3 stages AND identical to standard path!)
        ql_arr = np.array([ql_rf.get(g, ql_rf[-1]) for g in range(3)], dtype=np.float64)
        qh_arr = np.array([qh_rf.get(g, qh_rf[-1]) for g in range(3)], dtype=np.float64)
        q1_arr = np.array([q1_rf.get(g, q1_rf[-1]) for g in range(3)], dtype=np.float64)

        st_ref, _ = compute_causal_stage_bins(te_b.stage_proxy, be, 3)
        st_check = np.clip(np.digitize(te_b.stage_proxy, be, right=False), 0, 2)
        assert np.array_equal(st_check, st_ref), "Stage lookup mismatch!"
        assert len(np.unique(st_check)) == 3, f"Expected all 3 stages populated, got {np.unique(st_check)}"
        lo2_ref = np.maximum(0.0, te_b.q_lo_2s - _apply_stage_map(ql_rf, st_ref))
        hi2_ref = np.maximum(lo2_ref, te_b.q_hi_2s + _apply_stage_map(qh_rf, st_ref))
        lo1_ref = np.maximum(0.0, te_b.q_lo_1s - _apply_stage_map(q1_rf, st_ref))

        t0 = time.perf_counter()
        for _ in range(200):
            st_idx = np.clip(np.digitize(te_b.stage_proxy, be, right=False), 0, 2)
            lo2_fast = np.maximum(0.0, te_b.q_lo_2s - ql_arr[st_idx])
            hi2_fast = np.maximum(lo2_fast, te_b.q_hi_2s + qh_arr[st_idx])
            lo1_fast = np.maximum(0.0, te_b.q_lo_1s - q1_arr[st_idx])
        us_lookup_batch = (time.perf_counter() - t0) * 1e6 / (200.0 * n_te_cyc)
        assert np.allclose(lo2_fast, lo2_ref) and np.allclose(hi2_fast, hi2_ref) and np.allclose(lo1_fast, lo1_ref)

        # 3. True single-unit single-step raw-sensor -> rolling feature -> QuantileHGB -> 3-stage lookup (P50 / P95 us/step)
        rng_rt = np.random.default_rng(42)
        step_pairs = [(u, int(rng_rt.integers(0, len(u.cycles)))) for u in (te_u * (300 // max(len(te_u), 1) + 1))][:300]
        # Verify exact numerical equivalence of single-step raw featurization against pre-built features
        for u_chk, s_chk in step_pairs[:15]:
            assert np.allclose(featurize_single_step_raw(u_chk, s_chk), u_chk.features[s_chk], atol=1e-10)
        # Warmup
        for u_w, s_w in step_pairs[:10]:
            xr = featurize_single_step_raw(u_w, s_w)[None, :]
            _ = mdl.m_med.predict(xr)

        e2e_step_us = []
        lookup_step_us = []
        for u_s, s_s in step_pairs:
            t_a = time.perf_counter()
            x_row = featurize_single_step_raw(u_s, s_s)[None, :]
            med_v = max(0.0, float(mdl.m_med.predict(x_row)[0]))
            lo2_v = max(0.0, min(float(mdl.m_lo2.predict(x_row)[0]), med_v))
            hi2_v = max(med_v, float(mdl.m_hi2.predict(x_row)[0]))
            lo1_v = max(0.0, min(float(mdl.m_lo1.predict(x_row)[0]), med_v))
            t_b = time.perf_counter()
            cyc_v = float(u_s.cycles[s_s])
            g_v = 0 if cyc_v < be[0] else (1 if cyc_v < be[1] else 2)
            lo2_o = max(0.0, lo2_v - ql_arr[g_v])
            hi2_o = max(lo2_o, hi2_v + qh_arr[g_v])
            lo1_o = max(0.0, lo1_v - q1_arr[g_v])
            _ = (lo2_o, hi2_o, lo1_o)
            t_c = time.perf_counter()
            e2e_step_us.append((t_c - t_a) * 1e6)
            lookup_step_us.append((t_c - t_b) * 1e6)

        rows_rt.append({
            "dataset": ds_name,
            "K_total": len(cal_c),
            "K_unc": len(cal_unc),
            "cal_rows": len(cb_all.y_point),
            "ms_cox": ms_cox,
            "ms_dyncox": ms_dyncox,
            "ms_dr_rf": ms_drrf,
            "ms_dr_rbf": ms_drrbf,
            "ms_wc_crc": ms_wc,
            "ms_dr_crc": ms_crc,
            "us_single_step_p50": float(np.percentile(e2e_step_us, 50)),
            "us_single_step_p95": float(np.percentile(e2e_step_us, 95)),
            "us_backbone_e2e": us_batch_amortized,
            "us_cp_lookup_single_p50": float(np.percentile(lookup_step_us, 50)),
            "us_cp_lookup": us_lookup_batch,
        })
    df_rt = pd.DataFrame(rows_rt)
    df_rt.to_csv(os.path.join(OUT_DIR, "v19_runtime.csv"), index=False)
    print("\n--- Runtime Split Benchmark ---")
    print(df_rt.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    parser = argparse.ArgumentParser(description="SurvUnit Part 3: Multi-Backbone Validation & Split Latency Benchmark")
    parser.add_argument("mode", nargs="?", default="all", choices=["all", "runtime"])
    parser.add_argument("--mode", dest="mode_opt", default=None, choices=["all", "runtime"])
    parser.add_argument("--workers", type=int, default=None, help="Maximum parallel worker processes")
    args = parser.parse_args()
    run_mode = args.mode_opt if args.mode_opt is not None else args.mode
    if run_mode == "runtime":
        run_runtime_split_benchmark()
        sys.exit(0)
    tasks = []
    for bb in ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]:
        for ds in ["FD001", "FD002", "FD003", "FD004"]:
            for s in [42, 43, 44]:
                tasks.append((ds, "cmapss", bb, s))
        for ds in ["MIT", "HUST", "TJU", "XJTU"]:
            for s in [42, 43, 44]:
                tasks.append((ds, "battery", bb, s))
    default_w = min(48, max(1, (os.cpu_count() or 4) // 2))
    n_w = max(1, min(len(tasks), int(args.workers))) if args.workers is not None else default_w
    print(f"Running {len(tasks)} multi-backbone tasks across {n_w} workers...", flush=True)
    all_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for r in ex.map(_run_bb_task, tasks):
            all_rows.extend(r)
    df_bb = pd.DataFrame(all_rows)
    df_bb.to_csv(os.path.join(OUT_DIR, "v19_backbones_official.csv"), index=False)
    print("\n--- Multi-Backbone Summary (Weighted by Engine Count on C-MAPSS, Mean on Battery) ---")
    bb_rows = []
    for (dom, bb, m), g in df_bb.groupby(["domain", "backbone", "method"]):
        if dom == "cmapss":
            w = g["n_eval_units"].to_numpy(dtype=np.float64)
            bb_rows.append({
                "domain": dom, "backbone": bb, "method": m,
                "cov2": float(np.average(g["cov2"], weights=w)),
                "winkler2": float(np.average(g["winkler2"], weights=w)),
                "pinball1": float(np.average(g["pinball1"], weights=w)),
            })
        else:
            bb_rows.append({
                "domain": dom, "backbone": bb, "method": m,
                "cov2": float(g["cov2"].mean()),
                "winkler2": float(g["winkler2"].mean()),
                "pinball1": float(g["pinball1"].mean()),
            })
    print(pd.DataFrame(bb_rows).set_index(["domain", "backbone", "method"]).round(3).to_string())
    run_runtime_split_benchmark()
    print(f"\n=== PART 3 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
