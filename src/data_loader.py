"""Unified, leakage-free data loader and preprocessor for ConformalPHM.

Covers 8 public benchmarks across two domains:
- Lithium-ion batteries (PINN4SOH curated 16-feature + capacity CSVs):
  MIT (125 cells, 3 batches), HUST (77 cells), TJU (130 raw files, 126 cells with >=30 cycles, 3 chemistries), XJTU (55 cells).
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
    rul: np.ndarray  # shape (T,), remaining cycles to EoT / failure (capped on C-MAPSS)
    total_life: float  # T_end (for train/full units) or last_cycle + true_rul (for C-MAPSS test)
    cond_vec: np.ndarray  # unit-level initial operating-condition descriptor (first 10 burn-in cycles)
    rul_uncapped: Optional[np.ndarray] = None  # exact physical uncapped remaining cycles
    cond_seq: Optional[np.ndarray] = None  # shape (min(10, T), D_cond): causal prefix descriptors for cycles 1..min(10, T)

    def physical_rul(self) -> np.ndarray:
        """Return exact physical uncapped remaining useful life when available, else rul."""
        return self.rul_uncapped if self.rul_uncapped is not None else self.rul

    def causal_cond_vec(self, upto_cycle: float) -> np.ndarray:
        """Return strictly causal operating-condition descriptor using ONLY cycles <= min(upto_cycle, 10)."""
        if self.cond_seq is not None and float(upto_cycle) < 10.0:
            idx = max(0, min(int(np.floor(upto_cycle)) - 1, len(self.cond_seq) - 1))
            return self.cond_seq[idx]
        return self.cond_vec


def _extract_unit_cond_battery(df: pd.DataFrame, n_init: int = 10) -> np.ndarray:
    """Strictly causal unit-level operating condition descriptor from first n_init cycles."""
    sub = df.iloc[: max(1, min(n_init, len(df)))]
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


def _extract_unit_cond_seq_battery(df: pd.DataFrame, max_init: int = 10) -> np.ndarray:
    """Causal prefix descriptors for cycles 1..min(max_init, T)."""
    m = max(1, min(max_init, len(df)))
    return np.vstack([
        np.nan_to_num(_extract_unit_cond_battery(df, n_init=t), nan=0.0, posinf=0.0, neginf=0.0)
        for t in range(1, m + 1)
    ])


def _extract_unit_cond_seq_cmapss(g: pd.DataFrame, max_init: int = 10) -> np.ndarray:
    """Causal prefix descriptors for cycles 1..min(max_init, T) on C-MAPSS."""
    op_cols = ["op1", "op2", "op3", "s2", "s3", "s4", "s11"]
    arr = g[op_cols].to_numpy(dtype=np.float64)
    m = max(1, min(max_init, len(arr)))
    rows = []
    for t in range(1, m + 1):
        sub = arr[:t]
        rows.append(np.concatenate([sub.mean(axis=0), sub.std(axis=0, ddof=0)]))
    return np.vstack(rows)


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
        cond_seq = _extract_unit_cond_seq_battery(df, max_init=10)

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
                rul_uncapped=rul.copy(),
                cond_seq=cond_seq,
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
            # Strictly causal baseline mean over first min(t, 5) cycles (zero lookahead on t=1..4)
            init_cum = np.cumsum(X_base[: min(5, T)], axis=0) / np.arange(1, min(5, T) + 1, dtype=np.float64)[:, None]
            if T > 5:
                init_ref = np.vstack([init_cum, np.repeat(init_cum[-1:], T - 5, axis=0)])
            else:
                init_ref = init_cum
            X_delta = X_base - init_ref
            # Strictly causal 10-cycle rolling mean of sensors
            X_roll = pd.DataFrame(X_base).rolling(window=10, min_periods=1).mean().to_numpy(dtype=np.float64)
            X = np.hstack([cycles[:, None], X_base, X_delta, X_roll])
            fnames = (
                ["cycle"]
                + feat_cols
                + [f"{c}_d0" for c in feat_cols]
                + [f"{c}_rm10" for c in feat_cols]
            )
            # Strictly causal health indicator proxy: normalized L2 sensor drift scaled by causal cumulative mean drift
            drift = np.linalg.norm(X_delta[:, 3:], axis=1)
            cum_drift = np.cumsum(drift) / np.arange(1, T + 1, dtype=np.float64)
            hi = 1.0 / (1.0 + drift / (cum_drift + 1.0))

            # Operating condition descriptor from first 10 cycles (mean & std of op1..op3 + key sensors)
            op_sub = g[["op1", "op2", "op3", "s2", "s3", "s4", "s11"]].iloc[: min(10, T)]
            cond_vec = np.concatenate([op_sub.mean().to_numpy(), op_sub.std(ddof=0).to_numpy()])
            cond_seq = _extract_unit_cond_seq_cmapss(g, max_init=10)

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
                    rul_uncapped=raw_rul.copy(),
                    cond_seq=cond_seq,
                )
            )
        return out

    return _build_units(tr_df, is_test=False), _build_units(te_df, is_test=True)


def load_cmapss_official_unlabeled(
    raw_root: str,
    fd: str,
    rul_cap: float = CMAPSS_RUL_CAP,
) -> Tuple[List[UnitRecord], List[UnitRecord], List[int]]:
    """Stage 1 official C-MAPSS loader for multi-backbone validation: NEVER opens RUL_{fd}.txt!"""
    base = os.path.join(raw_root, "cmapss", "CMAPSSData")
    tr_df = pd.read_csv(os.path.join(base, f"train_{fd}.txt"), sep=r"\s+", header=None)
    te_df = pd.read_csv(os.path.join(base, f"test_{fd}.txt"), sep=r"\s+", header=None)
    tr_df.columns = CMAPSS_ALL_COLS
    te_df.columns = CMAPSS_ALL_COLS
    feat_cols = ["op1", "op2", "op3"] + CMAPSS_INFORMATIVE_SENSORS

    def _featurize(g: pd.DataFrame):
        g = g.sort_values("cycle")
        cycles = g["cycle"].to_numpy(dtype=np.float64)
        T = len(cycles)
        X_base = g[feat_cols].to_numpy(dtype=np.float64)
        init_cum = np.cumsum(X_base[: min(5, T)], axis=0) / np.arange(1, min(5, T) + 1, dtype=np.float64)[:, None]
        init_ref = np.vstack([init_cum, np.repeat(init_cum[-1:], T - 5, axis=0)]) if T > 5 else init_cum
        X_delta = X_base - init_ref
        X_roll = pd.DataFrame(X_base).rolling(window=10, min_periods=1).mean().to_numpy(dtype=np.float64)
        X = np.hstack([cycles[:, None], X_base, X_delta, X_roll])
        fnames = ["cycle"] + feat_cols + [f"{c}_d0" for c in feat_cols] + [f"{c}_rm10" for c in feat_cols]
        drift = np.linalg.norm(X_delta[:, 3:], axis=1)
        cum_drift = np.cumsum(drift) / np.arange(1, T + 1, dtype=np.float64)
        hi = 1.0 / (1.0 + drift / (cum_drift + 1.0))
        op_sub = g[["op1", "op2", "op3", "s2", "s3", "s4", "s11"]].iloc[: min(10, T)]
        cond_vec = np.concatenate([op_sub.mean().to_numpy(), op_sub.std(ddof=0).to_numpy()])
        cond_seq = _extract_unit_cond_seq_cmapss(g, max_init=10)
        return cycles, X, fnames, hi, cond_vec, cond_seq

    tr_units: List[UnitRecord] = []
    for uid, g in tr_df.groupby("unit", sort=True):
        cycles, X, fnames, hi, cond_vec, cond_seq = _featurize(g)
        max_c = float(cycles[-1])
        raw_rul = max_c - cycles
        rul = np.minimum(raw_rul, rul_cap) if rul_cap is not None else raw_rul
        tr_units.append(UnitRecord(
            dataset=fd, unit_id=f"{fd}_tr_{int(uid)}", sub_domain=fd,
            cycles=cycles, features=X, feature_names=fnames, hi=hi,
            rul=rul, total_life=max_c, cond_vec=cond_vec, rul_uncapped=raw_rul.copy(), cond_seq=cond_seq,
        ))

    te_groups = list(te_df.groupby("unit", sort=True))
    te_unlabeled: List[UnitRecord] = []
    for uid, g in te_groups:
        cycles, X, fnames, hi, cond_vec, cond_seq = _featurize(g)
        obs_len = float(len(cycles))
        nan_rul = np.full(len(cycles), np.nan, dtype=np.float64)
        te_unlabeled.append(UnitRecord(
            dataset=fd, unit_id=f"{fd}_te_{int(uid)}", sub_domain=fd,
            cycles=cycles, features=X, feature_names=fnames, hi=hi,
            rul=nan_rul, total_life=obs_len, cond_vec=cond_vec, rul_uncapped=nan_rul.copy(), cond_seq=cond_seq,
        ))
    return tr_units, te_unlabeled, list(range(len(te_unlabeled)))


def load_cmapss_native_calibration_only(
    raw_root: str,
    fd: str,
    seed: int = 42,
    rul_cap: float = CMAPSS_RUL_CAP,
) -> Tuple[List[UnitRecord], List[UnitRecord], List[UnitRecord], List[int]]:
    """Stage 1 of physically isolated C-MAPSS native pre-truncated calibration (NEVER opens RUL_{fd}.txt!).

    Reads ONLY `train_{fd}.txt` and `test_{fd}.txt`, splits official test engine indices 50/50
    into `cal_native` and `eval_unlabeled` BEFORE any RUL file access, and assigns `rul=NaN`,
    `rul_uncapped=NaN`, `total_life=len(cycles)` to BOTH `cal_native` and `eval_unlabeled`.
    Works identically even if `RUL_{fd}.txt` is absent from disk during training and calibration!
    """
    base = os.path.join(raw_root, "cmapss", "CMAPSSData")
    tr_df = pd.read_csv(os.path.join(base, f"train_{fd}.txt"), sep=r"\s+", header=None)
    te_df = pd.read_csv(os.path.join(base, f"test_{fd}.txt"), sep=r"\s+", header=None)
    tr_df.columns = CMAPSS_ALL_COLS
    te_df.columns = CMAPSS_ALL_COLS
    feat_cols = ["op1", "op2", "op3"] + CMAPSS_INFORMATIVE_SENSORS

    def _featurize(g: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray]:
        g = g.sort_values("cycle")
        cycles = g["cycle"].to_numpy(dtype=np.float64)
        T = len(cycles)
        X_base = g[feat_cols].to_numpy(dtype=np.float64)
        init_cum = np.cumsum(X_base[: min(5, T)], axis=0) / np.arange(1, min(5, T) + 1, dtype=np.float64)[:, None]
        init_ref = np.vstack([init_cum, np.repeat(init_cum[-1:], T - 5, axis=0)]) if T > 5 else init_cum
        X_delta = X_base - init_ref
        X_roll = pd.DataFrame(X_base).rolling(window=10, min_periods=1).mean().to_numpy(dtype=np.float64)
        X = np.hstack([cycles[:, None], X_base, X_delta, X_roll])
        fnames = ["cycle"] + feat_cols + [f"{c}_d0" for c in feat_cols] + [f"{c}_rm10" for c in feat_cols]
        drift = np.linalg.norm(X_delta[:, 3:], axis=1)
        cum_drift = np.cumsum(drift) / np.arange(1, T + 1, dtype=np.float64)
        hi = 1.0 / (1.0 + drift / (cum_drift + 1.0))
        op_sub = g[["op1", "op2", "op3", "s2", "s3", "s4", "s11"]].iloc[: min(10, T)]
        cond_vec = np.concatenate([op_sub.mean().to_numpy(), op_sub.std(ddof=0).to_numpy()])
        cond_seq = _extract_unit_cond_seq_cmapss(g, max_init=10)
        return cycles, X, fnames, hi, cond_vec, cond_seq

    tr_units: List[UnitRecord] = []
    for uid, g in tr_df.groupby("unit", sort=True):
        cycles, X, fnames, hi, cond_vec, cond_seq = _featurize(g)
        max_c = float(cycles[-1])
        raw_rul = max_c - cycles
        rul = np.minimum(raw_rul, rul_cap) if rul_cap is not None else raw_rul
        tr_units.append(UnitRecord(
            dataset=fd, unit_id=f"{fd}_tr_{int(uid)}", sub_domain=fd,
            cycles=cycles, features=X, feature_names=fnames, hi=hi,
            rul=rul, total_life=max_c, cond_vec=cond_vec, rul_uncapped=raw_rul.copy(), cond_seq=cond_seq,
        ))

    te_groups = list(te_df.groupby("unit", sort=True))
    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(len(te_groups))
    mid = len(te_groups) // 2
    cal_pos_sorted = sorted(int(i) for i in perm[:mid])
    eval_pos_sorted = sorted(int(i) for i in perm[mid:])

    cal_native: List[UnitRecord] = []
    for pos in cal_pos_sorted:
        uid, g = te_groups[pos]
        cycles, X, fnames, hi, cond_vec, cond_seq = _featurize(g)
        obs_len = float(len(cycles))
        nan_rul = np.full(len(cycles), np.nan, dtype=np.float64)
        cal_native.append(UnitRecord(
            dataset=fd, unit_id=f"{fd}_te_{int(uid)}", sub_domain=fd,
            cycles=cycles, features=X, feature_names=fnames, hi=hi,
            rul=nan_rul, total_life=obs_len, cond_vec=cond_vec, rul_uncapped=nan_rul.copy(), cond_seq=cond_seq,
        ))

    eval_unlabeled: List[UnitRecord] = []
    for pos in eval_pos_sorted:
        uid, g = te_groups[pos]
        cycles, X, fnames, hi, cond_vec, cond_seq = _featurize(g)
        obs_len = float(len(cycles))
        nan_rul = np.full(len(cycles), np.nan, dtype=np.float64)
        eval_unlabeled.append(UnitRecord(
            dataset=fd, unit_id=f"{fd}_te_{int(uid)}", sub_domain=fd,
            cycles=cycles, features=X, feature_names=fnames, hi=hi,
            rul=nan_rul, total_life=obs_len, cond_vec=cond_vec, rul_uncapped=nan_rul.copy(), cond_seq=cond_seq,
        ))

    return tr_units, cal_native, eval_unlabeled, eval_pos_sorted


def attach_cmapss_isolated_eval_labels(
    raw_root: str,
    fd: str,
    eval_pos_sorted: List[int],
    eval_unlabeled: List[UnitRecord],
    rul_cap: float = CMAPSS_RUL_CAP,
) -> List[UnitRecord]:
    """Stage 2 (post-calibration isolated scorer): opens `RUL_{fd}.txt` strictly AFTER calibration
    and extracts ONLY the line numbers matching `eval_pos_sorted` (calibration line numbers are skipped).
    """
    rul_path = os.path.join(raw_root, "cmapss", "CMAPSSData", f"RUL_{fd}.txt")
    eval_pos_set = set(eval_pos_sorted)
    eval_rul_map: Dict[int, float] = {}
    with open(rul_path, "r", encoding="utf-8") as fh:
        line_idx = 0
        for raw_line in fh:
            s = raw_line.strip()
            if not s:
                continue
            if line_idx in eval_pos_set:
                eval_rul_map[line_idx] = float(s)
            line_idx += 1

    eval_labeled: List[UnitRecord] = []
    for pos, u in zip(eval_pos_sorted, eval_unlabeled):
        max_c = float(u.cycles[-1])
        true_final_rul = eval_rul_map[pos]
        total_life = max_c + true_final_rul
        raw_rul = total_life - u.cycles
        rul = np.minimum(raw_rul, rul_cap) if rul_cap is not None else raw_rul
        eval_labeled.append(UnitRecord(
            dataset=u.dataset, unit_id=u.unit_id, sub_domain=u.sub_domain,
            cycles=u.cycles, features=u.features, feature_names=u.feature_names, hi=u.hi,
            rul=rul, total_life=total_life, cond_vec=u.cond_vec, rul_uncapped=raw_rul.copy(),
            cond_seq=u.cond_seq,
        ))
    return eval_labeled


def featurize_single_step_raw(u: UnitRecord, step_idx: int) -> np.ndarray:
    """Recompute a single cycle's feature vector directly from raw causal sensor buffers up to `step_idx`."""
    t_idx = int(step_idx)
    cyc_val = float(u.cycles[t_idx])
    if u.dataset.startswith("FD"):
        # Columns: [0]=cycle, [1:18]=raw 17 channels, [18:35]=d0, [35:52]=rm10
        x_raw_hist = u.features[: t_idx + 1, 1:18]
        init_ref = x_raw_hist[: min(5, t_idx + 1)].mean(axis=0)
        x_cur = x_raw_hist[t_idx]
        x_delta = x_cur - init_ref
        x_roll = x_raw_hist[max(0, t_idx - 9) : t_idx + 1].mean(axis=0)
        return np.concatenate([[cyc_val], x_cur, x_delta, x_roll])
    # Battery columns: [0:16]=raw cycle channels, [16]=cycle, [17]=soh, [18]=soh_drop, [19]=soh_slope10, [20]=soh_cummean
    x_raw_cur = u.features[t_idx, :16]
    soh_hist = u.hi[: t_idx + 1]
    soh_cur = float(soh_hist[t_idx])
    soh0 = float(soh_hist[0])
    soh_drop = soh0 - soh_cur
    soh_lag = float(soh_hist[t_idx - 10]) if t_idx >= 10 else soh0
    soh_slope10 = (soh_cur - soh_lag) / max(min(cyc_val, 10.0), 1.0)
    soh_cummean = float(soh_hist.mean())
    return np.nan_to_num(
        np.concatenate([x_raw_cur, [cyc_val, soh_cur, soh_drop, soh_slope10, soh_cummean]]),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


def load_cmapss_native_isolated(
    raw_root: str,
    fd: str,
    seed: int = 42,
    rul_cap: float = CMAPSS_RUL_CAP,
) -> Tuple[List[UnitRecord], List[UnitRecord], List[UnitRecord]]:
    """Convenience wrapper combining Stage 1 blind loader and Stage 2 isolated eval scorer."""
    tr_u, cal_nat, eval_unlab, eval_pos = load_cmapss_native_calibration_only(raw_root, fd, seed=seed, rul_cap=rul_cap)
    eval_lab = attach_cmapss_isolated_eval_labels(raw_root, fd, eval_pos, eval_unlab, rul_cap=rul_cap)
    return tr_u, cal_nat, eval_lab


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
