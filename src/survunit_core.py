"""DR-SurvUnit-CP & DR-SurvUnit-CRC: Doubly-Robust Martingale-Augmented Conformal Prognostics
and Risk-Controlled Maintenance for Right-Censored Longitudinal Degradation Systems.

Implements:
1. Industrial right-censoring simulators (mixed Type-I administrative + random Weibull removal,
   and covariate-dependent censoring C _|_ E | Z) with strict trajectory truncation at T_k = min(E_k, C_k).
2. Censoring survival models:
   - Nonparametric Kaplan-Meier product-limit estimator G_hat(u) = P(C >= u)
   - Operating-condition-stratified Kaplan-Meier estimator
   - Semi-parametric L2-regularized Cox Proportional Hazards censoring model (Breslow partial likelihood)
3. Exact discrete-time Martingale AIPCW influence function psi^DR_k(U; G_hat, m_hat) satisfying
   exact telescoping psi^DR_k(1; G_hat, 1) == 1 to machine precision.
4. Cross-fitted (leave-one-unit-out) Doubly-Robust Asymmetric Split-Tail Conformal Calibration
   (DR-SurvUnit-CP) combining:
   - Survival-conditioned IPCW-debiased kernel augmentation m_hat(q | E > t_j, Z_k)
   - Zero-assumption deterministic censored trajectory bounds (Y_{k,t} > C_k - t)
   - Pool-Adjacent-Violators isotonic monotone projection (L_inf contraction)
   - Optional causal life-stage stratification (G strata)
5. Partial-Observability Doubly-Robust Conformal Risk Control (DR-SurvUnit-CRC):
   - Recognizes censored units whose maintenance trigger fired safely before censoring
     (tau_k(lambda) <= C_k - L_lead => ell_k(lambda) = 0 deterministically observed!)
   - Applies Martingale AIPCW to remaining risk-censored units.
6. Strictly proper scoring rules (two-sided Winkler/Interval Score, one-sided Pinball Loss)
   and unit-level reliability diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

from data_loader import UnitRecord


# ---------------------------------------------------------------------------
# 1. Right-Censored Unit Representation & Industrial Censoring Simulator
# ---------------------------------------------------------------------------

@dataclass
class CensoredUnitRecord:
    """A unit observed up to T_k = min(E_k, C_k) with event indicator Delta_k = I(E_k <= C_k)."""
    base: UnitRecord
    observed_duration: float
    event: int
    censor_time: float
    truncated_record: UnitRecord


def _truncate_unit(u: UnitRecord, max_len: int) -> UnitRecord:
    m = max(1, min(int(max_len), len(u.cycles)))
    return UnitRecord(
        dataset=u.dataset,
        unit_id=u.unit_id,
        sub_domain=u.sub_domain,
        cycles=u.cycles[:m].copy(),
        features=u.features[:m].copy(),
        feature_names=list(u.feature_names),
        hi=u.hi[:m].copy(),
        rul=u.rul[:m].copy(),
        total_life=u.total_life,
        cond_vec=u.cond_vec.copy(),
    )


def apply_industrial_censoring(
    units: List[UnitRecord],
    target_censor_rate: float,
    mechanism: str = "mixed_admin_random",
    seed: int = 42,
    min_obs_cycles: int = 15,
) -> List[CensoredUnitRecord]:
    """Apply genuine non-informative or covariate-dependent right-censoring (zero leakage)."""
    if target_censor_rate <= 1e-6:
        return [
            CensoredUnitRecord(
                base=u,
                observed_duration=float(len(u.cycles)),
                event=1,
                censor_time=float("inf"),
                truncated_record=u,
            )
            for u in units
        ]

    rng = np.random.default_rng(seed)
    n = len(units)
    lifetimes = np.array([float(len(u.cycles)) for u in units], dtype=np.float64)

    u_admin = rng.uniform(0.65, 1.35, size=n)
    u_weib = rng.weibull(2.0, size=n)

    if mechanism == "covariate_dependent":
        Z = np.vstack([u.cond_vec for u in units])
        Zs = StandardScaler().fit_transform(Z)
        z_score = Zs.mean(axis=1)
        z_mult = np.exp(-0.45 * np.clip(z_score, -2.0, 2.0))
    else:
        z_mult = np.ones(n, dtype=np.float64)

    def _draw_c(tau_scale: float) -> np.ndarray:
        c_admin = tau_scale * u_admin * z_mult
        c_rand = 1.6 * tau_scale * u_weib * z_mult
        c = np.minimum(c_admin, c_rand)
        return np.maximum(np.floor(c), float(min_obs_cycles))

    lo_s = float(min_obs_cycles) * 0.5
    hi_s = float(np.max(lifetimes)) * 4.0
    for _ in range(40):
        mid = 0.5 * (lo_s + hi_s)
        rate = float(np.mean(_draw_c(mid) < lifetimes))
        if rate > target_censor_rate:
            lo_s = mid
        else:
            hi_s = mid
    c_final = _draw_c(0.5 * (lo_s + hi_s))

    out: List[CensoredUnitRecord] = []
    for u, c_k, e_k in zip(units, c_final, lifetimes):
        is_event = 1 if e_k <= c_k else 0
        t_obs = int(e_k) if is_event == 1 else int(min(e_k - 1, max(min_obs_cycles, c_k)))
        trunc = _truncate_unit(u, t_obs)
        out.append(
            CensoredUnitRecord(
                base=u,
                observed_duration=float(t_obs),
                event=is_event,
                censor_time=float(c_k),
                truncated_record=trunc,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 2. Censoring Survival Models: Kaplan-Meier, Stratified KM, and Cox PH
# ---------------------------------------------------------------------------

@dataclass
class KMCensoringModel:
    """Left-continuous Kaplan-Meier estimator of censoring survival G(u) = P(C >= u)."""
    event_times: np.ndarray
    surv_after: np.ndarray

    def predict_ge(self, times: np.ndarray) -> np.ndarray:
        t = np.asarray(times, dtype=np.float64)
        if len(self.event_times) == 0:
            return np.ones_like(t, dtype=np.float64)
        idx = np.searchsorted(self.event_times, t, side="left") - 1
        out = np.ones_like(t, dtype=np.float64)
        valid = idx >= 0
        out[valid] = self.surv_after[idx[valid]]
        return out


def fit_kaplan_meier_censoring(durations: np.ndarray, events: np.ndarray) -> KMCensoringModel:
    T = np.asarray(durations, dtype=np.float64)
    D = np.asarray(events, dtype=np.int64)
    censor_ind = 1 - D
    uniq_c_times = np.unique(T[censor_ind == 1])
    if len(uniq_c_times) == 0:
        return KMCensoringModel(event_times=np.array([]), surv_after=np.array([]))
    surv = 1.0
    surv_vals = []
    for t in uniq_c_times:
        n_risk = int(np.sum(T >= t))
        d_cens = int(np.sum((T == t) & (censor_ind == 1)))
        if n_risk > 0:
            surv *= max(0.0, 1.0 - d_cens / n_risk)
        surv_vals.append(surv)
    return KMCensoringModel(event_times=uniq_c_times, surv_after=np.asarray(surv_vals, dtype=np.float64))


def km_censoring_table(T: np.ndarray, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Kaplan-Meier censoring times and right-continuous survival matrix G_r (K, M)."""
    T = np.asarray(T, dtype=np.float64)
    D = np.asarray(D, dtype=np.int64)
    c_ind = 1 - D
    uniq_c = np.unique(T[c_ind == 1])
    K, M = len(T), len(uniq_c)
    if M == 0:
        return uniq_c, np.ones((K, 0), dtype=np.float64)
    g_r = np.ones(M, dtype=np.float64)
    surv = 1.0
    for j, t in enumerate(uniq_c):
        n_risk = float(np.sum(T >= t))
        d_c = float(np.sum((T == t) & (c_ind == 1)))
        surv *= max(0.0, 1.0 - d_c / max(n_risk, 1.0))
        g_r[j] = surv
    return uniq_c, np.broadcast_to(g_r[None, :], (K, M)).copy()


class CoxCensoringModel:
    """Semi-parametric L2-regularized Cox Proportional Hazards model for censoring C | Z."""

    def __init__(self, l2_reg: float = 1.0):
        self.l2_reg = l2_reg
        self.scaler = StandardScaler()
        self.beta: Optional[np.ndarray] = None
        self.c_times: np.ndarray = np.array([])
        self.base_dh: np.ndarray = np.array([])

    def fit(self, durations: np.ndarray, events: np.ndarray, Z: np.ndarray) -> "CoxCensoringModel":
        T = np.asarray(durations, dtype=np.float64)
        c_ind = 1 - np.asarray(events, dtype=np.int64)
        Zs = np.clip(self.scaler.fit_transform(np.asarray(Z, dtype=np.float64)), -5.0, 5.0)
        n, p = Zs.shape
        if int(c_ind.sum()) < 3:
            self.beta = np.zeros(p, dtype=np.float64)
            self.c_times = np.array([])
            self.base_dh = np.array([])
            return self

        uniq_c = np.unique(T[c_ind == 1])

        def neg_pl(b: np.ndarray) -> float:
            eta = np.clip(Zs @ b, -12.0, 12.0)
            exp_eta = np.exp(eta)
            ll = 0.0
            for t in uniq_c:
                at_risk = T >= t
                d_mask = (T == t) & (c_ind == 1)
                d_j = int(d_mask.sum())
                ll += float(eta[d_mask].sum()) - d_j * np.log(float(exp_eta[at_risk].sum()) + 1e-12)
            return -ll / max(int(c_ind.sum()), 1) + 0.5 * self.l2_reg * float(np.dot(b, b)) / max(n, 1)

        res = minimize(neg_pl, np.zeros(p, dtype=np.float64), method="BFGS", options={"maxiter": 60})
        self.beta = res.x
        exp_eta = np.exp(np.clip(Zs @ self.beta, -12.0, 12.0))
        dh = []
        for t in uniq_c:
            d_j = float(np.sum((T == t) & (c_ind == 1)))
            denom = float(np.sum(exp_eta[T >= t]))
            dh.append(d_j / max(denom, 1e-12))
        self.c_times = uniq_c
        self.base_dh = np.asarray(dh, dtype=np.float64)
        return self

    def censoring_table(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (c_times, G_right_mat [N, M]) using product-limit survival for exact telescoping."""
        Zs = np.clip(self.scaler.transform(np.asarray(Z, dtype=np.float64)), -5.0, 5.0)
        M = len(self.c_times)
        if M == 0:
            return self.c_times, np.ones((len(Zs), 0), dtype=np.float64)
        mult = np.exp(np.clip(Zs @ self.beta, -12.0, 12.0))
        dh = np.minimum(mult[:, None] * self.base_dh[None, :], 0.95)
        G_right = np.cumprod(1.0 - dh, axis=1)
        return self.c_times, G_right

    def predict_ge(self, times: np.ndarray, Z: np.ndarray) -> np.ndarray:
        c_times, G_right = self.censoring_table(Z)
        t = np.asarray(times, dtype=np.float64)
        if len(c_times) == 0:
            return np.ones(len(t), dtype=np.float64)
        idx = np.searchsorted(c_times, t, side="left") - 1
        out = np.ones(len(t), dtype=np.float64)
        valid = idx >= 0
        out[valid] = G_right[np.arange(len(t))[valid], idx[valid]]
        return out


@dataclass
class StratifiedKMCensoringModel:
    scaler: StandardScaler
    kmeans: KMeans
    cluster_models: Dict[int, KMCensoringModel]
    global_model: KMCensoringModel

    def predict_ge(self, times: np.ndarray, cond_vecs: np.ndarray) -> np.ndarray:
        labels = self.kmeans.predict(self.scaler.transform(cond_vecs))
        out = np.empty(len(times), dtype=np.float64)
        for c_id in np.unique(labels):
            m = labels == c_id
            mdl = self.cluster_models.get(int(c_id), self.global_model)
            out[m] = mdl.predict_ge(times[m])
        return out


def fit_stratified_km_censoring(
    durations: np.ndarray,
    events: np.ndarray,
    cond_vecs: np.ndarray,
    n_clusters: int = 3,
    min_per_cluster: int = 12,
    seed: int = 42,
) -> StratifiedKMCensoringModel:
    global_mdl = fit_kaplan_meier_censoring(durations, events)
    k = min(n_clusters, max(1, len(durations) // min_per_cluster))
    scaler = StandardScaler()
    Zs = scaler.fit_transform(cond_vecs)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(Zs)
    cluster_mdls: Dict[int, KMCensoringModel] = {}
    for c_id in range(k):
        m = labels == c_id
        cluster_mdls[c_id] = fit_kaplan_meier_censoring(durations[m], events[m]) if int(np.sum(m)) >= min_per_cluster else global_mdl
    return StratifiedKMCensoringModel(scaler=scaler, kmeans=km, cluster_models=cluster_mdls, global_model=global_mdl)


def compute_unit_ipcw_weights(
    censored_units: List[CensoredUnitRecord],
    eta_floor: float = 0.10,
    stratified: bool = False,
    use_cox: bool = False,
    seed: int = 42,
) -> Tuple[Dict[str, float], float, float]:
    """Compute IPCW weights w_k = 1 / max(G_hat(E_k | Z_k), eta_floor) for uncensored units."""
    durations = np.array([cu.observed_duration for cu in censored_units], dtype=np.float64)
    events = np.array([cu.event for cu in censored_units], dtype=np.int64)

    if use_cox and len(censored_units) >= 15:
        conds = np.vstack([cu.truncated_record.cond_vec for cu in censored_units])
        mdl = CoxCensoringModel(l2_reg=2.0).fit(durations, events, conds)
        g_vals = mdl.predict_ge(durations, conds)
    elif stratified and len(censored_units) >= 24:
        conds = np.vstack([cu.truncated_record.cond_vec for cu in censored_units])
        mdl = fit_stratified_km_censoring(durations, events, conds, seed=seed)
        g_vals = mdl.predict_ge(durations, conds)
    else:
        mdl = fit_kaplan_meier_censoring(durations, events)
        g_vals = mdl.predict_ge(durations)

    weight_map: Dict[str, float] = {}
    w_list = []
    for cu, g_k in zip(censored_units, g_vals):
        if cu.event == 1:
            w_k = 1.0 / max(float(g_k), float(eta_floor))
            weight_map[cu.base.unit_id] = w_k
            w_list.append(w_k)

    if len(w_list) == 0:
        return {}, 1.0 / eta_floor, 0.0
    w_arr = np.asarray(w_list, dtype=np.float64)
    w_max = float(max(np.max(w_arr), 1.0 / max(eta_floor, 1e-6)))
    ess = float((w_arr.sum() ** 2) / (len(w_arr) * np.sum(w_arr ** 2) + 1e-12))
    return weight_map, w_max, ess


# ---------------------------------------------------------------------------
# 3. Exact Martingale AIPCW Engine & Cross-Fitted DR-SurvUnit-CP (Theorem 3)
# ---------------------------------------------------------------------------

def martingale_aipcw_unit_values(
    T: np.ndarray,
    D: np.ndarray,
    U_obs: np.ndarray,
    m_at_ctimes: np.ndarray,
    c_times: np.ndarray,
    G_right_mat: np.ndarray,
    eta: float = 0.10,
) -> np.ndarray:
    """Exact discrete-time Martingale AIPCW influence function psi^DR_k (shape K, Q).

    For every unit k in {1..K}:
      - If D_k == 1 (uncensored at T_k):
          psi_k = U_obs[k] / G_hat(T_k) - sum_{t_j < T_k} m_k(t_j) * dLambda_eff_j / G_hat(t_j^+)
      - If D_k == 0 (censored at T_k):
          psi_k = m_k(T_k) / G_hat(T_k^+) - sum_{t_j <= T_k} m_k(t_j) * dLambda_eff_j / G_hat(t_j^+)

    Satisfies the exact telescoping identity: psi_k(1; G_hat, 1) == 1.0 to machine precision (~1e-15).
    """
    K, Q = U_obs.shape
    M = len(c_times)
    if M == 0:
        return U_obs.copy()

    G_r = np.maximum(np.asarray(G_right_mat, dtype=np.float64), float(eta))
    G_l = np.hstack([np.ones((K, 1), dtype=np.float64), G_r[:, :-1]])
    dh_eff = np.maximum(0.0, 1.0 - G_r / G_l)

    psi = np.zeros((K, Q), dtype=np.float64)
    for k in range(K):
        if D[k] == 1:
            j_end = int(np.searchsorted(c_times, T[k], side="left"))
            g_tk = float(G_r[k, j_end - 1]) if j_end > 0 else 1.0
            val = U_obs[k] / g_tk
            if j_end > 0:
                coeff = dh_eff[k, :j_end] / G_r[k, :j_end]
                val = val - (coeff[:, None] * m_at_ctimes[k, :j_end, :]).sum(axis=0)
            psi[k] = val
        else:
            j_end = int(np.searchsorted(c_times, T[k], side="right"))
            if j_end > 0:
                g_tk_r = float(G_r[k, j_end - 1])
                jump = m_at_ctimes[k, j_end - 1, :] / g_tk_r
                coeff = dh_eff[k, :j_end] / G_r[k, :j_end]
                psi[k] = jump - (coeff[:, None] * m_at_ctimes[k, :j_end, :]).sum(axis=0)
            else:
                psi[k] = m_at_ctimes[k, 0, :]
    return psi


def _fit_censoring_table(
    T: np.ndarray, D: np.ndarray, Z: np.ndarray, censoring_model: str = "km"
) -> Tuple[np.ndarray, np.ndarray]:
    if censoring_model == "cox" and len(T) >= 15 and int((1 - D).sum()) >= 3:
        cox = CoxCensoringModel(l2_reg=2.0).fit(T, D, Z)
        return cox.censoring_table(Z)
    return km_censoring_table(T, D)


def _precompute_dr_kernel_context(
    cal_cens: List[CensoredUnitRecord],
    cb_all,
    cal_stages_all: Optional[np.ndarray],
    eta: float = 0.10,
    censoring_model: str = "km",
    rul_cap: Optional[float] = None,
) -> Dict:
    """Precompute full-fleet censoring survival and F_{t_j^-}-predictable LOUO kernels ONCE per fold.

    Every feature used inside the LOUO kernel at censoring time t_j is strictly F_{t_j^-}-predictable
    and computed identically for all at-risk units (both Delta_k=1 and Delta_k=0), preserving the
    exact zero-mean martingale property of Theorem 3 with zero left-truncation distortion.
    """
    K = len(cal_cens)
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])
    Zs = StandardScaler().fit_transform(Z)

    c_times, G_r = _fit_censoring_table(T, D, Z, censoring_model=censoring_model)
    M = len(c_times)

    unit_rows = {}
    for k, cu in enumerate(cal_cens):
        uid = cu.base.unit_id
        m = cb_all.unit_ids == uid
        unit_rows[k] = (
            cb_all.cycles[m],
            cb_all.y_point[m],
            cb_all.q_hi_2s[m] - cb_all.q_lo_2s[m],
            cb_all.q_hi_2s[m],
            cal_stages_all[m] if cal_stages_all is not None else np.zeros(int(np.sum(m)), dtype=np.int64),
        )

    g_unc_w = np.ones(K, dtype=np.float64)
    if M > 0:
        G_r_safe = np.maximum(G_r, float(eta))
        for k in range(K):
            j_end = int(np.searchsorted(c_times, T[k], side="left"))
            g_tk = float(G_r_safe[k, j_end - 1]) if j_end > 0 else 1.0
            g_unc_w[k] = 1.0 / g_tk

    unc_mask = (D == 1)
    weights_per_j = []
    donors_per_j = []
    for j, t_j in enumerate(c_times):
        feats = np.zeros((K, 3), dtype=np.float64)
        for k in range(K):
            cyc, yp, wid, qh, _ = unit_rows[k]
            obs_m = cyc <= t_j
            if np.any(obs_m):
                feats[k, 0] = yp[obs_m][-1]
                feats[k, 1] = wid[obs_m][-1]
                y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                if rul_cap is not None:
                    y_min = np.minimum(y_min, float(rul_cap))
                feats[k, 2] = float(np.mean(np.maximum(y_min - qh[obs_m], 0.0)))
        at_risk = T >= t_j
        if int(np.sum(at_risk)) >= 2:
            mu = feats[at_risk].mean(axis=0)
            sd = np.maximum(feats[at_risk].std(axis=0), 1e-6)
            fn = np.clip((feats - mu) / sd, -4.0, 4.0)
        else:
            fn = np.zeros_like(feats)
        F_joint = np.hstack([Zs, fn])
        d2 = np.sum((F_joint[:, None, :] - F_joint[None, :, :]) ** 2, axis=2)
        pos_d2 = d2[d2 > 0]
        bw = max(float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0, 1.0)
        Kj = np.exp(-0.5 * d2 / bw)
        np.fill_diagonal(Kj, 0.0)  # strict leave-one-unit-out cross-fitting!

        donors = unc_mask & (T > t_j)
        if int(donors.sum()) < 3:
            unc_idx = np.where(unc_mask)[0]
            if len(unc_idx) > 0:
                top = unc_idx[np.argsort(T[unc_idx])[-min(3, len(unc_idx)):]]
                donors = np.zeros(K, dtype=bool)
                donors[top] = True
        Wj = Kj[:, donors] * g_unc_w[None, donors]
        Ws = Wj.sum(axis=1, keepdims=True)
        zr = Ws[:, 0] < 1e-12
        if np.any(zr):
            Wj[zr] = g_unc_w[None, donors]
            Ws = Wj.sum(axis=1, keepdims=True)
        weights_per_j.append(Wj / Ws)
        donors_per_j.append(donors)

    return {
        "K": K, "T": T, "D": D, "c_times": c_times, "G_r": G_r, "M": M,
        "unit_rows": unit_rows, "weights_per_j": weights_per_j, "donors_per_j": donors_per_j,
    }


def calibrate_dr_survunit_tail(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    score_kind: str,
    alpha_tail: float,
    eta: float = 0.10,
    censoring_model: str = "km",
    stage_filter: Optional[int] = None,
    cal_stages_unc: Optional[np.ndarray] = None,
    cal_stages_all: Optional[np.ndarray] = None,
    min_unc_units: int = 6,
    rul_cap: Optional[float] = None,
    two_sided: bool = True,
    n_grid: int = 240,
    _ctx: Optional[Dict] = None,
    _f_glob_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    """Cross-Fitted (Leave-One-Unit-Out) Exact Martingale AIPCW Conformal Quantile (DR-SurvUnit-CP).

    Combines:
      1. Full-fleet censoring survival model G_hat (zero left-truncation distortion);
      2. Strictly F_{t_j^-}-predictable LOUO kernel augmentation using static covariates Z_k and
         live trajectory states (y_hat, width, capped deterministic excess);
      3. Strictly F_{t_j^-}-predictable upper-tail deterministic bound Y_{k,t} >= min(t_j - t, R_max)
         enforced identically across all at-risk units (both Delta_k=1 and Delta_k=0);
      4. Full-fleet Ratio AIPCW stage estimator with empirical-Bayes shrinkage toward global DR CDF
         and PAV isotonic monotone projection (L_inf contraction).
    """
    ctx = _ctx if _ctx is not None else _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model, rul_cap=rul_cap
    )
    K, T, D, c_times, G_r, M = ctx["K"], ctx["T"], ctx["D"], ctx["c_times"], ctx["G_r"], ctx["M"]
    unit_rows, weights_per_j, donors_per_j = ctx["unit_rows"], ctx["weights_per_j"], ctx["donors_per_j"]

    def _extract_scores(st_f: Optional[int]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        sc: Dict[str, np.ndarray] = {}
        A_ind = np.zeros(K, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            uid = cu.base.unit_id
            if cu.event == 1:
                m = cb_unc.unit_ids == uid
                if st_f is not None and cal_stages_unc is not None:
                    m = m & (cal_stages_unc == st_f)
                if np.any(m):
                    A_ind[k] = 1.0
                    if score_kind == "lo2":
                        sc[uid] = cb_unc.q_lo_2s[m] - cb_unc.y_true[m]
                    elif score_kind == "hi2":
                        sc[uid] = cb_unc.y_true[m] - cb_unc.q_hi_2s[m]
                    else:
                        sc[uid] = cb_unc.q_lo_1s[m] - cb_unc.y_true[m]
            else:
                m = cb_all.unit_ids == uid
                if st_f is not None and cal_stages_all is not None:
                    m = m & (cal_stages_all == st_f)
                if np.any(m):
                    A_ind[k] = 1.0
        return sc, A_ind

    if _f_glob_cache is not None:
        grid, f_glob = _f_glob_cache
        Q = len(grid)
    else:
        glob_sc, _ = _extract_scores(None)
        if len(glob_sc) == 0:
            return 0.0
        all_s = np.concatenate(list(glob_sc.values()))
        lo_g = float(np.percentile(all_s, 0.5)) - 5.0
        hi_g = float(np.max(all_s)) + max(5.0, 0.10 * abs(float(np.max(all_s))))
        if score_kind == "hi2":
            for k, cu in enumerate(cal_cens):
                if cu.event == 0:
                    cyc, _, _, qh, _ = unit_rows[k]
                    if len(cyc) > 0:
                        y_min = np.maximum(cu.observed_duration - cyc, 0.0)
                        if rul_cap is not None:
                            y_min = np.minimum(y_min, float(rul_cap))
                        hi_g = max(hi_g, float(np.max(y_min - qh)) + 5.0)
        grid = np.linspace(lo_g, hi_g, n_grid)
        Q = len(grid)
        f_glob = None

    def _compute_dr_cdf(sc_dict: Dict[str, np.ndarray], A_ind: np.ndarray, st_f: Optional[int]) -> np.ndarray:
        is_stage = st_f is not None
        U_obs = np.zeros((K, Q), dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            if cu.event == 1 and cu.base.unit_id in sc_dict:
                U_obs[k] = (sc_dict[cu.base.unit_id][:, None] <= grid[None, :]).mean(axis=0)
        if M == 0:
            if is_stage:
                return np.clip(U_obs.mean(axis=0) / max(float(A_ind.mean()), 1e-6), 0.0, 1.0)
            return U_obs.mean(axis=0)

        m_num = np.zeros((K, M, Q), dtype=np.float64)
        m_den = np.ones((K, M, 1), dtype=np.float64)
        for j, t_j in enumerate(c_times):
            donors = donors_per_j[j]
            pred_u = weights_per_j[j] @ U_obs[donors]
            if score_kind == "hi2":
                # Strictly F_{t_j^-}-predictable upper-tail deterministic bound for ALL at-risk units
                for k in range(K):
                    if T[k] >= t_j:
                        cyc, _, _, qh, st_k = unit_rows[k]
                        obs_m = (cyc <= t_j) & (st_k == st_f) if is_stage else (cyc <= t_j)
                        if np.any(obs_m):
                            y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            det_ub = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                            pred_u[k] = np.minimum(pred_u[k], det_ub)
            m_num[:, j, :] = pred_u
            if is_stage:
                pred_a = weights_per_j[j] @ A_ind[donors, None]
                pred_a[A_ind > 0.5, 0] = 1.0
                m_den[:, j, :] = pred_a

        psi_num = martingale_aipcw_unit_values(T, D, U_obs, m_num, c_times, G_r, eta=eta)
        num = np.mean(psi_num, axis=0)
        if is_stage:
            psi_den = martingale_aipcw_unit_values(T, D, A_ind[:, None], m_den, c_times, G_r, eta=eta)
            den = max(float(np.mean(psi_den)), 0.05)
            f_raw = num / den
        else:
            f_raw = num
        return IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), f_raw)

    if f_glob is None:
        glob_sc, _ = _extract_scores(None)
        f_glob = _compute_dr_cdf(glob_sc, np.ones(K, dtype=np.float64), st_f=None)

    if stage_filter is not None:
        st_sc, A_st = _extract_scores(stage_filter)
        ku_st = len(st_sc)
        if ku_st >= min_unc_units:
            f_st = _compute_dr_cdf(st_sc, A_st, st_f=stage_filter)
            gamma = (ku_st - 4.0) / (ku_st - 4.0 + 12.0)
            f_use = gamma * f_st + (1.0 - gamma) * f_glob
        else:
            f_use = f_glob
    else:
        f_use = f_glob

    if two_sided:
        target = min(1.0 - alpha_tail + 0.5 / (K + 1.0), 0.995)
    else:
        target = min((1.0 - alpha_tail) * (K + 1.0) / K, 0.995)
    idx = np.searchsorted(f_use, target, side="left")
    return float(grid[min(idx, Q - 1)])


def calibrate_dr_survunit_stage_cp(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    cal_stages_unc: np.ndarray,
    cal_stages_all: np.ndarray,
    alpha: float = 0.10,
    eta: float = 0.10,
    censoring_model: str = "km",
    stage_adaptive: bool = True,
    min_unc_units: int = 6,
    rul_cap: Optional[float] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]:
    """Full DR-SurvUnit-CP calibrator returning stage maps (q_lo_map, q_hi_map, q_1s_map)."""
    ctx = _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model, rul_cap=rul_cap
    )
    q_lo_glob = calibrate_dr_survunit_tail(
        cal_cens, cb_unc, cb_all, "lo2", alpha / 2.0, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, two_sided=True, _ctx=ctx,
    )
    q_hi_glob = calibrate_dr_survunit_tail(
        cal_cens, cb_unc, cb_all, "hi2", alpha / 2.0, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, two_sided=True, _ctx=ctx,
    )
    q_1s_glob = calibrate_dr_survunit_tail(
        cal_cens, cb_unc, cb_all, "lo1", alpha, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, two_sided=False, _ctx=ctx,
    )
    if not stage_adaptive:
        return {-1: q_lo_glob}, {-1: q_hi_glob}, {-1: q_1s_glob}

    q_lo_map, q_hi_map, q_1s_map = {-1: q_lo_glob}, {-1: q_hi_glob}, {-1: q_1s_glob}
    for g in np.unique(cal_stages_all):
        gi = int(g)
        q_lo_map[gi] = calibrate_dr_survunit_tail(
            cal_cens, cb_unc, cb_all, "lo2", alpha / 2.0, eta=eta, censoring_model=censoring_model,
            stage_filter=gi, cal_stages_unc=cal_stages_unc, cal_stages_all=cal_stages_all,
            min_unc_units=min_unc_units, rul_cap=rul_cap, two_sided=True, _ctx=ctx,
        )
        q_hi_map[gi] = calibrate_dr_survunit_tail(
            cal_cens, cb_unc, cb_all, "hi2", alpha / 2.0, eta=eta, censoring_model=censoring_model,
            stage_filter=gi, cal_stages_unc=cal_stages_unc, cal_stages_all=cal_stages_all,
            min_unc_units=min_unc_units, rul_cap=rul_cap, two_sided=True, _ctx=ctx,
        )
        q_1s_map[gi] = calibrate_dr_survunit_tail(
            cal_cens, cb_unc, cb_all, "lo1", alpha, eta=eta, censoring_model=censoring_model,
            stage_filter=gi, cal_stages_unc=cal_stages_unc, cal_stages_all=cal_stages_all,
            min_unc_units=min_unc_units, rul_cap=rul_cap, two_sided=False, _ctx=ctx,
        )
    return q_lo_map, q_hi_map, q_1s_map


# ---------------------------------------------------------------------------
# 4. Pure IPCW & Classical Conformal Calibrators (Baselines & Ablations)
# ---------------------------------------------------------------------------

def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weight: float = 1.0,
    finite_fallback: bool = False,
) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if len(scores) == 0:
        return np.inf
    denom = float(weights.sum()) + float(max(test_weight, 0.0))
    if denom <= 0.0:
        return conformal_quantile(scores, alpha)
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    p_sorted = weights[order] / denom
    cdf = np.cumsum(p_sorted)
    idx = np.searchsorted(cdf, 1.0 - alpha, side="left")
    if idx >= len(s_sorted):
        return float(s_sorted[-1]) if finite_fallback else np.inf
    return float(s_sorted[idx])


def compute_causal_stage_bins(
    stage_proxy: np.ndarray,
    bin_edges: Optional[np.ndarray] = None,
    n_bins: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    proxy = np.asarray(stage_proxy, dtype=np.float64)
    if bin_edges is None:
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        bin_edges = np.quantile(proxy, qs)
    bins = np.digitize(proxy, bin_edges, right=False)
    return bins.astype(np.int64), bin_edges


def compute_regularized_scale(
    raw_scale: np.ndarray,
    stages: np.ndarray,
    stage_medians: Optional[Dict[int, float]] = None,
    beta_reg: float = 0.25,
    eps_floor: float = 1.0,
) -> Tuple[np.ndarray, Dict[int, float]]:
    s_raw = np.maximum(np.asarray(raw_scale, dtype=np.float64), eps_floor)
    st = np.asarray(stages, dtype=np.int64)
    if stage_medians is None:
        stage_medians = {}
        global_med = float(max(np.median(s_raw), eps_floor))
        for g in np.unique(st):
            stage_medians[int(g)] = float(max(np.median(s_raw[st == g]), eps_floor))
        stage_medians[-1] = global_med
    ref = np.array([stage_medians.get(int(g), stage_medians[-1]) for g in st], dtype=np.float64)
    return np.maximum((1.0 - beta_reg) * s_raw + beta_reg * ref, eps_floor), stage_medians


def calibrate_ipcw_unit_cp(
    cal_scores: np.ndarray,
    cal_unit_ids: np.ndarray,
    unit_weight_map: Dict[str, float],
    alpha: float,
    test_weight_mode: str = "stabilized",
    w_max: Optional[float] = None,
    finite_fallback: bool = False,
) -> float:
    uniq, inv, counts = np.unique(cal_unit_ids, return_inverse=True, return_counts=True)
    if len(uniq) == 0:
        return np.inf
    u_weights = np.array([unit_weight_map.get(u, 1.0) for u in uniq], dtype=np.float64)
    obs_w = u_weights[inv] / counts[inv]
    w_te = float(w_max) if (test_weight_mode == "exact" and w_max is not None) else float(np.mean(u_weights))
    return weighted_conformal_quantile(cal_scores, obs_w, alpha, test_weight=w_te, finite_fallback=finite_fallback)


def calibrate_survunit_stage_cp(
    cal_scores: np.ndarray,
    cal_unit_ids: np.ndarray,
    cal_stages: np.ndarray,
    unit_weight_map: Dict[str, float],
    alpha: float,
    min_units_per_bin: int = 8,
    test_weight_mode: str = "stabilized",
    w_max: Optional[float] = None,
    finite_fallback: bool = True,
) -> Dict[int, float]:
    global_q = calibrate_ipcw_unit_cp(
        cal_scores, cal_unit_ids, unit_weight_map, alpha,
        test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=finite_fallback,
    )
    stage_qs: Dict[int, float] = {}
    for g in np.unique(cal_stages):
        m = cal_stages == g
        u_sub = cal_unit_ids[m]
        if len(np.unique(u_sub)) < min_units_per_bin:
            stage_qs[int(g)] = global_q
        else:
            q_g = calibrate_ipcw_unit_cp(
                cal_scores[m], u_sub, unit_weight_map, alpha,
                test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=finite_fallback,
            )
            stage_qs[int(g)] = q_g if np.isfinite(q_g) else global_q
    stage_qs[-1] = global_q
    return stage_qs


def calibrate_asymmetric_survunit(
    cal_y: np.ndarray,
    cal_q_lo: np.ndarray,
    cal_q_hi: np.ndarray,
    cal_unit_ids: np.ndarray,
    cal_stages: np.ndarray,
    unit_weight_map: Dict[str, float],
    alpha: float = 0.10,
    min_units_per_bin: int = 8,
    stage_adaptive: bool = True,
    test_weight_mode: str = "stabilized",
    w_max: Optional[float] = None,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    s_lo = np.asarray(cal_q_lo, dtype=np.float64) - np.asarray(cal_y, dtype=np.float64)
    s_hi = np.asarray(cal_y, dtype=np.float64) - np.asarray(cal_q_hi, dtype=np.float64)
    if stage_adaptive:
        q_lo_map = calibrate_survunit_stage_cp(
            s_lo, cal_unit_ids, cal_stages, unit_weight_map, alpha / 2.0,
            min_units_per_bin=min_units_per_bin, test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=True,
        )
        q_hi_map = calibrate_survunit_stage_cp(
            s_hi, cal_unit_ids, cal_stages, unit_weight_map, alpha / 2.0,
            min_units_per_bin=min_units_per_bin, test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=True,
        )
    else:
        ql = calibrate_ipcw_unit_cp(s_lo, cal_unit_ids, unit_weight_map, alpha / 2.0, test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=True)
        qh = calibrate_ipcw_unit_cp(s_hi, cal_unit_ids, unit_weight_map, alpha / 2.0, test_weight_mode=test_weight_mode, w_max=w_max, finite_fallback=True)
        q_lo_map, q_hi_map = {-1: ql}, {-1: qh}
    return q_lo_map, q_hi_map


# ---------------------------------------------------------------------------
# 5. Closed-Loop Maintenance: Pure IPCW CRC & Partial-Observability DR-SurvUnit-CRC
# ---------------------------------------------------------------------------

@dataclass
class MaintenanceResult:
    lambda_hat: float
    target_risk: float
    failure_rate: float
    mean_cost: float
    mean_wasted_rul: float
    n_units: int


def simulate_unit_maintenance(
    true_ruls: np.ndarray,
    lower_bounds: np.ndarray,
    threshold_lambda: float,
    cost_preventive: float = 1.0,
    cost_failure: float = 10.0,
    lead_time: float = 10.0,
) -> Tuple[bool, float, float]:
    trig = np.where(lower_bounds <= threshold_lambda)[0]
    if len(trig) == 0:
        return True, 0.0, float(cost_failure)
    t_star = int(trig[0])
    rem = float(true_ruls[t_star])
    if rem < lead_time:
        return True, 0.0, float(cost_failure)
    return False, rem - lead_time, float(cost_preventive)


def calibrate_survunit_crc(
    cal_units_true_ruls: List[np.ndarray],
    cal_units_lower_bounds: List[np.ndarray],
    cal_unit_weights: np.ndarray,
    alpha_risk: float,
    lead_time: float = 10.0,
    w_test: Optional[float] = None,
    enforce_lead_floor: bool = True,
    n_grid: int = 250,
) -> float:
    w = np.maximum(np.asarray(cal_unit_weights, dtype=np.float64), 0.0)
    if len(cal_units_true_ruls) == 0 or w.sum() <= 0:
        return float(lead_time)
    wt = float(np.mean(w)) if w_test is None else float(w_test)
    lo = float(lead_time) if enforce_lead_floor else 0.0
    all_lb = np.concatenate(cal_units_lower_bounds)
    hi = max(lo + 10.0, float(np.max(all_lb)) + 5.0)
    grid = np.linspace(lo, hi, n_grid)
    denom = float(w.sum()) + wt
    for lam in grid:
        losses = np.array([
            1.0 if simulate_unit_maintenance(r, lb, float(lam), lead_time=lead_time)[0] else 0.0
            for r, lb in zip(cal_units_true_ruls, cal_units_lower_bounds)
        ], dtype=np.float64)
        if (float(np.dot(w, losses)) + wt) / denom <= alpha_risk:
            return float(lam)
    return float(grid[-1])


def calibrate_dr_survunit_crc(
    cal_cens: List[CensoredUnitRecord],
    cal_ruls_by_uid: Dict[str, np.ndarray],
    cal_lbs_by_uid: Dict[str, np.ndarray],
    alpha_risk: float,
    lead_time: float = 10.0,
    eta: float = 0.10,
    censoring_model: str = "km",
    n_grid: int = 180,
) -> float:
    """Theorem 4: Partial-Observability Doubly-Robust Conformal Risk Control (DR-SurvUnit-CRC).

    For each censored unit k (Delta_k = 0), if trigger tau_k(lambda) <= C_k - L_lead, then
    true RUL at trigger exceeds C_k - tau_k(lambda) >= L_lead, so ell_k(lambda) = 0 is
    deterministically observed (partial observability!). Remaining risk-censored units enter
    through the cross-fitted Martingale AIPCW influence function.
    """
    K = len(cal_cens)
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])
    Zs = StandardScaler().fit_transform(Z)
    d2 = np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=2)
    pos_d2 = d2[d2 > 0]
    bw = max(float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0, 1.0)
    K_mat = np.exp(-0.5 * d2 / bw)
    np.fill_diagonal(K_mat, 0.0)

    c_times, G_r = _fit_censoring_table(T, D, Z, censoring_model=censoring_model)
    M = len(c_times)

    lbs_list = [cal_lbs_by_uid[cu.base.unit_id] for cu in cal_cens]
    max_lb = max(float(np.max(lb)) for lb in lbs_list)
    grid = np.linspace(lead_time, max(lead_time + 10.0, max_lb + 5.0), n_grid)

    # Precompute IPCW donor weights so kernel conditional risk m_hat is debiased
    g_unc_w = np.ones(K, dtype=np.float64)
    if M > 0:
        G_r_safe = np.maximum(G_r, float(eta))
        for k in range(K):
            j_end = int(np.searchsorted(c_times, T[k], side="left"))
            g_tk = float(G_r_safe[k, j_end - 1]) if j_end > 0 else 1.0
            g_unc_w[k] = 1.0 / g_tk

    # Evaluate Martingale AIPCW risk across full grid, then apply antitonic projection (L_inf contraction!)
    r_raw = np.zeros(len(grid), dtype=np.float64)
    k_eff = max(float(np.sum(D == 1)), 1.0)
    unc_mask = (D == 1)

    for gi, lam in enumerate(grid):
        L_obs = np.zeros((K, 1), dtype=np.float64)
        trig_cycles = np.full(K, np.inf, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            uid = cu.base.unit_id
            lb = cal_lbs_by_uid[uid]
            trig = np.where(lb <= lam)[0]
            if len(trig) > 0:
                trig_cycles[k] = float(trig[0] + 1)
            if cu.event == 1:
                L_obs[k, 0] = 1.0 if simulate_unit_maintenance(cal_ruls_by_uid[uid], lb, float(lam), lead_time=lead_time)[0] else 0.0

        if M == 0:
            r_raw[gi] = float(L_obs.mean())
        else:
            m_at_ct = np.zeros((K, M, 1), dtype=np.float64)
            for j, t_j in enumerate(c_times):
                donors = unc_mask & (T > t_j) & (trig_cycles > t_j - lead_time)
                if int(donors.sum()) < 2:
                    donors = unc_mask & (T > t_j)
                if int(donors.sum()) < 2:
                    donors = unc_mask
                Wj = K_mat[:, donors] * g_unc_w[None, donors]
                Ws = Wj.sum(axis=1, keepdims=True)
                zr = Ws[:, 0] < 1e-12
                if np.any(zr):
                    Wj[zr] = g_unc_w[None, donors]
                    Ws = Wj.sum(axis=1, keepdims=True)
                pred_j = (Wj @ L_obs[donors]) / Ws
                pred_j[trig_cycles <= (t_j - lead_time), 0] = 0.0
                m_at_ct[:, j, :] = pred_j

            psi = martingale_aipcw_unit_values(T, D, L_obs, m_at_ct, c_times, G_r, eta=eta)
            r_raw[gi] = float(np.mean(psi))

    # Antitonic (monotonically non-increasing) PAV projection + finite-sample conformal cushion
    r_iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0).fit_transform(np.arange(len(grid)), r_raw)
    r_upper = (r_iso * k_eff + 1.0) / (k_eff + 1.0)
    feasible = np.where(r_upper <= alpha_risk)[0]
    if len(feasible) > 0:
        return float(grid[int(feasible[0])])
    return float(grid[-1])


def evaluate_maintenance_fleet(
    test_units_true_ruls: List[np.ndarray],
    test_units_lower_bounds: List[np.ndarray],
    threshold_lambda: float,
    cost_preventive: float = 1.0,
    cost_failure: float = 10.0,
    lead_time: float = 10.0,
    wasted_cycle_penalty: float = 0.5,
) -> MaintenanceResult:
    fails, costs, wastes = [], [], []
    for r, lb in zip(test_units_true_ruls, test_units_lower_bounds):
        failed, wasted, base_c = simulate_unit_maintenance(
            r, lb, threshold_lambda, cost_preventive=cost_preventive,
            cost_failure=cost_failure, lead_time=lead_time,
        )
        total_life = max(float(r[0]) + 1.0, 1.0)
        c = base_c + wasted_cycle_penalty * (wasted / total_life) * cost_preventive
        fails.append(1.0 if failed else 0.0)
        costs.append(c)
        wastes.append(wasted)
    return MaintenanceResult(
        lambda_hat=float(threshold_lambda),
        target_risk=float("nan"),
        failure_rate=float(np.mean(fails)),
        mean_cost=float(np.mean(costs)),
        mean_wasted_rul=float(np.mean(wastes)),
        n_units=len(test_units_true_ruls),
    )


# ---------------------------------------------------------------------------
# 6. Strictly Proper Scoring Rules & Unit-Level Evaluation Metrics
# ---------------------------------------------------------------------------

def winkler_interval_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def pinball_loss_lower(y_true: np.ndarray, lower: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    return alpha * np.maximum(y - lo, 0.0) + (1.0 - alpha) * np.maximum(lo - y, 0.0)


def evaluate_intervals(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    unit_ids: np.ndarray, stages: Optional[np.ndarray] = None, alpha: float = 0.10,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)
    cov = ((y >= lo) & (y <= hi)).astype(np.float64)
    width = hi - lo
    winkler = winkler_interval_score(y, lo, hi, alpha=alpha)

    uniq = np.unique(unit_ids)
    u_cov = np.array([cov[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_width = np.array([width[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_winkler = np.array([winkler[unit_ids == u].mean() for u in uniq], dtype=np.float64)

    res: Dict[str, float] = {
        "pooled_cov": float(cov.mean()),
        "unit_cov_mean": float(u_cov.mean()),
        "unit_cov_q10": float(np.quantile(u_cov, 0.10)),
        "unit_cov_std": float(u_cov.std(ddof=0)),
        "unit_width_mean": float(u_width.mean()),
        "unit_winkler_mean": float(u_winkler.mean()),
        "n_test_units": int(len(uniq)),
    }
    if stages is not None:
        st_covs = []
        for g in sorted(np.unique(stages)):
            m = stages == g
            u_g = np.unique(unit_ids[m])
            if len(u_g) > 0:
                cg = float(np.mean([cov[m & (unit_ids == u)].mean() for u in u_g]))
                res[f"stage{int(g)}_cov"] = cg
                st_covs.append(cg)
        res["worst_stage_cov"] = float(min(st_covs)) if st_covs else float("nan")
    return res


def evaluate_one_sided(
    y_true: np.ndarray, lower: np.ndarray,
    unit_ids: np.ndarray, stages: Optional[np.ndarray] = None, alpha: float = 0.10,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    cov = (y >= lo).astype(np.float64)
    margin = np.maximum(y - lo, 0.0)
    viol = np.maximum(lo - y, 0.0)
    pb = pinball_loss_lower(y, lo, alpha=alpha)

    uniq = np.unique(unit_ids)
    u_cov = np.array([cov[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_margin = np.array([margin[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_pb = np.array([pb[unit_ids == u].mean() for u in uniq], dtype=np.float64)

    res: Dict[str, float] = {
        "pooled_cov": float(cov.mean()),
        "unit_cov_mean": float(u_cov.mean()),
        "unit_cov_q10": float(np.quantile(u_cov, 0.10)),
        "unit_margin_mean": float(u_margin.mean()),
        "unit_violation_mean": float(np.mean([viol[unit_ids == u].mean() for u in uniq])),
        "unit_pinball_mean": float(u_pb.mean()),
        "n_test_units": int(len(uniq)),
    }
    if stages is not None:
        st_covs = []
        for g in sorted(np.unique(stages)):
            m = stages == g
            u_g = np.unique(unit_ids[m])
            if len(u_g) > 0:
                cg = float(np.mean([cov[m & (unit_ids == u)].mean() for u in u_g]))
                res[f"stage{int(g)}_cov"] = cg
                st_covs.append(cg)
        res["worst_stage_cov"] = float(min(st_covs)) if st_covs else float("nan")
    return res
