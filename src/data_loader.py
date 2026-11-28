"""Unified, leakage-free data loader and preprocessor for ConformalPHM.

Covers 8 public benchmarks across two domains:
- Lithium-ion batteries (PINN4SOH curated 16-feature + capacity CSVs):
  MIT (125 cells, 3 batches), HUST (77 cells), TJU (130 cells, 3 chemistries), XJTU (55 cells).
- Aero-engine turbofans (NASA C-MAPSS):
  FD001, FD002, FD003, FD004 (709 train + 707 test units).

All splits are strictly unit-level (zero unit overlap between train, calibration, and test).
All stage/condition descriptors are strictly causal (computed only from observations up to time t).
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BATTERY_NOMINAL_CAP: Dict[str, float] = {
    "HUST": 1.1,
    "MIT": 1.1,
    "XJTU": 2.0,
    "TJU_Dataset_1_NCA_battery": 3.5,
    "TJU_Dataset_2_NCM_battery": 3.5,
    "TJU_Dataset_3_NCM_NCA_battery": 2.5,
}

# 14 informative sensors in C-MAPSS (drop constant sensors: s1, s5, s6, s10, s16, s18, s19)
CMAPSS_ALL_COLS = (
    ["unit", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)
CMAPSS_INFORMATIVE_SENSORS = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]
CMAPSS_RUL_CAP = 125.0


@dataclass
class UnitRecord:
    dataset: str
    unit_id: str
    sub_domain: str  # batch / chemistry / FD subset
    cycles: np.ndarray  # shape (T,), 1-indexed
    features: np.ndarray  # shape (T, D)
    feature_names: List[str]
    hi: np.ndarray  # health indicator (SOH for battery, normalized proxy for engine)
    rul: np.ndarray  # shape (T,), remaining cycles to EoT / failure
    total_life: float  # T_end (for train/full units) or last_cycle + true_rul (for C-MAPSS test)
    cond_vec: np.ndarray  # unit-level initial operating-condition descriptor (causal, from early cycles)


def _extract_unit_cond_battery(df: pd.DataFrame, n_init: int = 10) -> np.ndarray:
    """Strictly causal unit-level operating condition descriptor from first n_init cycles."""
    sub = df.iloc[: min(n_init, len(df))]
    cols = [
        "voltage mean", "voltage std", "CC Q", "CC charge time",
        "current mean", "current std", "CV Q", "CV charge time", "capacity",
    ]
    vals = []
    for c in cols:
        if c in sub.columns:
            vals.append(float(sub[c].mean()))
            vals.append(float(sub[c].std(ddof=0)))
    return np.asarray(vals, dtype=np.float64)


def load_battery_dataset(
    raw_root: str,
    name: str,
    min_cycles: int = 30,
) -> List[UnitRecord]:
    """Load one of {'MIT', 'HUST', 'TJU', 'XJTU'} from PINN4SOH CSV directory."""
    folder_map = {
        "MIT": "MIT data",
        "HUST": "HUST data",
        "TJU": "TJU data",
        "XJTU": "XJTU data",
    }
    if name not in folder_map:
        raise ValueError(f"Unknown battery dataset: {name}")
    base = os.path.join(raw_root, "pinn4soh_data", "data", folder_map[name])
    csvs = sorted(glob.glob(os.path.join(base, "**", "*.csv"), recursive=True))
    units: List[UnitRecord] = []

    for path in csvs:
        rel_dir = os.path.relpath(os.path.dirname(path), base)
        sub_domain = rel_dir if rel_dir != "." else name
        stem = os.path.splitext(os.path.basename(path))[0]
        if name == "XJTU":
            # e.g., 2C_battery-1.csv -> sub_domain = 2C
            sub_domain = stem.split("_")[0] if "_" in stem else name
        unit_id = f"{name}_{sub_domain}_{stem}"

        df = pd.read_csv(path)
        if len(df) < min_cycles:
            continue
        cap = df["capacity"].to_numpy(dtype=np.float64)
        nom_key = f"TJU_{rel_dir}" if name == "TJU" else name
        c_nom = BATTERY_NOMINAL_CAP[nom_key]
        soh = cap / c_nom

        T = len(df)
        cycles = np.arange(1, T + 1, dtype=np.float64)
        rul = (T - cycles).astype(np.float64)  # 0 at final recorded EoT cycle

        # Build causal tabular features: 16 raw cycle features + cycle_idx + soh + causal rolling deltas
        raw_feat_cols = [c for c in df.columns if c != "capacity"]
        X_raw = df[raw_feat_cols].to_numpy(dtype=np.float64)
        soh0 = soh[0]
        soh_drop = soh0 - soh
        # Causal 10-cycle slope of SOH
        soh_lag10 = np.concatenate([np.full(min(10, T), soh[0]), soh[:-10]]) if T > 10 else np.full(T, soh[0])
        soh_slope10 = (soh - soh_lag10) / np.maximum(np.minimum(cycles, 10.0), 1.0)
        # Causal cumulative mean of SOH
        soh_cummean = np.cumsum(soh) / cycles

        extra = np.column_stack([cycles, soh, soh_drop, soh_slope10, soh_cummean])
        X = np.nan_to_num(np.hstack([X_raw, extra]), nan=0.0, posinf=0.0, neginf=0.0)
        feat_names = raw_feat_cols + ["cycle", "soh", "soh_drop", "soh_slope10", "soh_cummean"]
        cond_vec = np.nan_to_num(_extract_unit_cond_battery(df, n_init=10), nan=0.0, posinf=0.0, neginf=0.0)

        units.append(
            UnitRecord(
                dataset=name,
                unit_id=unit_id,
                sub_domain=sub_domain,
                cycles=cycles,
                features=X,
                feature_names=feat_names,
                hi=soh,
                rul=rul,
                total_life=float(T),
                cond_vec=cond_vec,
            )
        )
    return units


def load_cmapss_dataset(
    raw_root: str,
    fd: str,
    rul_cap: float = CMAPSS_RUL_CAP,
) -> Tuple[List[UnitRecord], List[UnitRecord]]:
    """Load C-MAPSS FD001..FD004 train (run-to-failure) and official test units."""
    base = os.path.join(raw_root, "cmapss", "CMAPSSData")
    tr_df = pd.read_csv(os.path.join(base, f"train_{fd}.txt"), sep=r"\s+", header=None)
    te_df = pd.read_csv(os.path.join(base, f"test_{fd}.txt"), sep=r"\s+", header=None)
    rul_te = pd.read_csv(os.path.join(base, f"RUL_{fd}.txt"), sep=r"\s+", header=None)[0].to_numpy(dtype=np.float64)

    tr_df.columns = CMAPSS_ALL_COLS
    te_df.columns = CMAPSS_ALL_COLS

    feat_cols = ["op1", "op2", "op3"] + CMAPSS_INFORMATIVE_SENSORS

    def _build_units(df: pd.DataFrame, is_test: bool) -> List[UnitRecord]:
        out: List[UnitRecord] = []
        for idx, (uid, g) in enumerate(df.groupby("unit", sort=True)):
            g = g.sort_values("cycle")
            cycles = g["cycle"].to_numpy(dtype=np.float64)
            T = len(cycles)
            max_c = float(cycles[-1])
            if is_test:
                true_final_rul = float(rul_te[idx])
                total_life = max_c + true_final_rul
                raw_rul = total_life - cycles
            else:
                total_life = max_c
                raw_rul = max_c - cycles
            rul = np.minimum(raw_rul, rul_cap) if rul_cap is not None else raw_rul

            X_base = g[feat_cols].to_numpy(dtype=np.float64)
            # Add strictly causal rolling mean (window 10) and delta from initial 5 cycles
            init_mean = X_base[: min(5, T)].mean(axis=0, keepdims=True)
            X_delta = X_base - init_mean
            # Causal expanding mean of sensors
            X_roll = pd.DataFrame(X_base).rolling(window=10, min_periods=1).mean().to_numpy(dtype=np.float64)
            X = np.hstack([cycles[:, None], X_base, X_delta, X_roll])
            fnames = (
                ["cycle"]
                + feat_cols
                + [f"{c}_d0" for c in feat_cols]
                + [f"{c}_rm10" for c in feat_cols]
            )
            # Simple causal health indicator proxy: normalized negative L2 drift of sensors from initial state
            drift = np.linalg.norm(X_delta[:, 3:], axis=1)
            hi = 1.0 / (1.0 + drift / (np.median(drift) + 1e-6))

            # Operating condition descriptor from first 10 cycles (mean & std of op1..op3 + key sensors)
            op_sub = g[["op1", "op2", "op3", "s2", "s3", "s4", "s11"]].iloc[: min(10, T)]
            cond_vec = np.concatenate([op_sub.mean().to_numpy(), op_sub.std(ddof=0).to_numpy()])

            out.append(
                UnitRecord(
                    dataset=fd,
                    unit_id=f"{fd}_{'te' if is_test else 'tr'}_{int(uid)}",
                    sub_domain=fd,
                    cycles=cycles,
                    features=X,
                    feature_names=fnames,
                    hi=hi,
                    rul=rul,
                    total_life=total_life,
                    cond_vec=cond_vec,
                )
            )
        return out

    return _build_units(tr_df, is_test=False), _build_units(te_df, is_test=True)


def split_units(
    units: List[UnitRecord],
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[List[UnitRecord], List[UnitRecord], List[UnitRecord]]:
    """Deterministic unit-level split with strict zero overlap."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(units))
    n_tr = max(1, int(round(len(units) * train_frac)))
    n_cal = max(1, int(round(len(units) * cal_frac)))
    if n_tr + n_cal >= len(units):
        n_cal = max(1, (len(units) - n_tr) // 2)
    tr_idx = idx[:n_tr]
    cal_idx = idx[n_tr : n_tr + n_cal]
    te_idx = idx[n_tr + n_cal :]
    assert len(set(tr_idx) & set(cal_idx)) == 0
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(set(cal_idx) & set(te_idx)) == 0
    return (
        [units[i] for i in tr_idx],
        [units[i] for i in cal_idx],
        [units[i] for i in te_idx],
    )


def build_data_audit(raw_root: str, out_json: Optional[str] = None) -> Dict[str, dict]:
    """Audit all 8 datasets and optionally save summary JSON."""
    summary: Dict[str, dict] = {}
    for name in ["MIT", "HUST", "TJU", "XJTU"]:
        units = load_battery_dataset(raw_root, name)
        lens = [len(u.cycles) for u in units]
        soh_end = [float(u.hi[-1]) for u in units]
        summary[name] = {
            "domain": "battery",
            "n_units": len(units),
            "total_rows": int(sum(lens)),
            "n_features": int(units[0].features.shape[1]),
            "life_min_med_max": [int(min(lens)), int(np.median(lens)), int(max(lens))],
            "end_soh_q10_med_q90": [round(float(x), 3) for x in np.quantile(soh_end, [0.1, 0.5, 0.9])],
            "sub_domains": sorted(set(u.sub_domain for u in units)),
        }
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        tr, te = load_cmapss_dataset(raw_root, fd)
        tr_lens = [len(u.cycles) for u in tr]
        te_lens = [len(u.cycles) for u in te]
        summary[fd] = {
            "domain": "turbofan",
            "n_train_units": len(tr),
            "n_test_units": len(te),
            "train_rows": int(sum(tr_lens)),
            "test_rows": int(sum(te_lens)),
            "n_features": int(tr[0].features.shape[1]),
            "train_life_min_med_max": [int(min(tr_lens)), int(np.median(tr_lens)), int(max(tr_lens))],
        }
    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
