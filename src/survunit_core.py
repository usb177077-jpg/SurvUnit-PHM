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
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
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


def _truncate_unit(u: UnitRecord, max_len: int, blind_labels: bool = False) -> UnitRecord:
    m = max(1, min(int(max_len), len(u.cycles)))
    c_vec = u.causal_cond_vec(float(m)).copy() if hasattr(u, "causal_cond_vec") else u.cond_vec.copy()
    c_seq = u.cond_seq[: min(m, len(u.cond_seq))].copy() if getattr(u, "cond_seq", None) is not None else None
    if blind_labels:
        nan_rul = np.full(m, np.nan, dtype=np.float64)
        return UnitRecord(
            dataset=u.dataset,
            unit_id=u.unit_id,
            sub_domain=u.sub_domain,
            cycles=u.cycles[:m].copy(),
            features=u.features[:m].copy(),
            feature_names=list(u.feature_names),
            hi=u.hi[:m].copy(),
            rul=nan_rul,
            total_life=float(m),
            cond_vec=c_vec,
            rul_uncapped=nan_rul.copy(),
            cond_seq=c_seq,
        )
    rul_unc = u.rul_uncapped[:m].copy() if getattr(u, "rul_uncapped", None) is not None else None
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
        cond_vec=c_vec,
        rul_uncapped=rul_unc,
        cond_seq=c_seq,
    )


def apply_industrial_censoring(
    units: List[UnitRecord],
    target_censor_rate: float,
    mechanism: str = "mixed_admin_random",
    seed: int = 42,
    min_obs_cycles: int = 15,
    pilot_units: Optional[List[UnitRecord]] = None,
    strip_hidden_labels: bool = True,
    pilot_seed: Optional[int] = None,
) -> List[CensoredUnitRecord]:
    """Apply genuine non-informative, covariate, CAR, or MNAR right-censoring.

    When `pilot_units` is supplied (recommended: pass disjoint training units `tr_u`), all covariate
    scalers, PCA axes, health-indicator moments/directions, and hazard rate parameters are fitted and
    frozen strictly on `pilot_units`, then applied independently unit-by-unit to `units` (zero future
    outcome calibration on `units` and zero cross-unit dependence). Passing an explicit `pilot_seed`
    locks identical numerical pilot parameters across training and calibration batches.
    Raises `ValueError` if `pilot_units` is passed with fewer than 3 units (never silently falls back).
    """
    if pilot_units is not None and len(pilot_units) < 3:
        raise ValueError(f"pilot_units must contain at least 3 units for pilot-frozen censoring, got {len(pilot_units)}.")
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

    use_pilot = pilot_units is not None
    ref_units = pilot_units if use_pilot else units
    eff_pilot_seed = (int(pilot_seed) + 7919) if pilot_seed is not None else (int(seed) + 7919)
    rng_pilot = np.random.default_rng(eff_pilot_seed)
    rng = np.random.default_rng(seed)

    n_ref = len(ref_units)
    ref_lifetimes = np.array([float(len(u.cycles)) for u in ref_units], dtype=np.float64)
    n = len(units)
    lifetimes = np.array([float(len(u.cycles)) for u in units], dtype=np.float64)

    def _pack_records(c_final: np.ndarray) -> List[CensoredUnitRecord]:
        out_recs: List[CensoredUnitRecord] = []
        for u, c_k, e_k in zip(units, c_final, lifetimes):
            is_event = 1 if e_k <= c_k else 0
            t_obs = int(e_k) if is_event == 1 else int(min(e_k - 1, max(min_obs_cycles, c_k)))
            blind = bool(strip_hidden_labels and is_event == 0)
            trunc = _truncate_unit(u, t_obs, blind_labels=blind)
            base_rec = trunc if blind else u
            out_recs.append(
                CensoredUnitRecord(
                    base=base_rec,
                    observed_duration=float(t_obs),
                    event=is_event,
                    censor_time=float(c_k),
                    truncated_record=trunc,
                )
            )
        return out_recs

    Z_ref = np.vstack([u.cond_vec for u in ref_units])
    Z_tgt = np.vstack([u.cond_vec for u in units])
    z_scaler = StandardScaler().fit(Z_ref)
    Zs_ref = np.clip(z_scaler.transform(Z_ref), -3.0, 3.0)
    Zs_tgt = np.clip(z_scaler.transform(Z_tgt), -3.0, 3.0)
    if Zs_ref.shape[1] >= 1 and n_ref >= 3:
        pca = PCA(n_components=1).fit(Zs_ref)
        pc_ref_raw = pca.transform(Zs_ref)[:, 0]
        pc_sd = max(float(np.std(pc_ref_raw)), 1e-6)
        pc_ref = pc_ref_raw / pc_sd
        pc_tgt = pca.transform(Zs_tgt)[:, 0] / pc_sd
    else:
        pc_ref = Zs_ref[:, 0]
        pc_tgt = Zs_tgt[:, 0]

    if mechanism == "dynamic_health_car":
        ref_hi = np.concatenate([u.hi for u in ref_units])
        hi_mu, hi_sd = float(np.mean(ref_hi)), max(float(np.std(ref_hi)), 1e-6)
        corrs = [
            float(np.corrcoef(np.arange(len(u.hi)), u.hi)[0, 1])
            for u in ref_units
            if len(u.hi) > 5 and float(np.std(u.hi)) > 1e-9
        ]
        sign = -1.0 if (len(corrs) > 0 and float(np.mean(corrs)) < 0.0) else 1.0

        def _make_risk_seqs(us: List[UnitRecord], z_pcs: np.ndarray) -> List[np.ndarray]:
            return [
                np.exp(np.clip(1.25 * (sign * (u.hi - hi_mu) / hi_sd) + 0.65 * z_pcs[i], -3.0, 3.0))
                for i, u in enumerate(us)
            ]

        ref_risks = _make_risk_seqs(ref_units, pc_ref)
        tgt_risks = _make_risk_seqs(units, pc_tgt) if use_pilot else ref_risks
        exp_tgt = rng.exponential(1.0, size=n)
        exp_ref = rng_pilot.exponential(1.0, size=n_ref) if use_pilot else exp_tgt

        def _sim_car(base_lam: float, r_list: List[np.ndarray], e_draws: np.ndarray) -> np.ndarray:
            cs = np.empty(len(r_list), dtype=np.float64)
            for i, (r_t, eu) in enumerate(zip(r_list, e_draws)):
                cum_h = np.cumsum(base_lam * r_t)
                cum_h[:min_obs_cycles] = 0.0
                hit = np.where(cum_h >= eu)[0]
                cs[i] = float(hit[0] + 1) if len(hit) > 0 else float("inf")
            return cs

        lo_l, hi_l = 1e-6, 0.5
        for _ in range(40):
            mid = 0.5 * (lo_l + hi_l)
            if float(np.mean(_sim_car(mid, ref_risks, exp_ref) < ref_lifetimes)) < target_censor_rate:
                lo_l = mid
            else:
                hi_l = mid
        c_final = _sim_car(0.5 * (lo_l + hi_l), tgt_risks, exp_tgt)
        return _pack_records(c_final)

    if mechanism == "competing_risks":
        ref_hi = np.concatenate([u.hi for u in ref_units])
        hi_mu, hi_sd = float(np.mean(ref_hi)), max(float(np.std(ref_hi)), 1e-6)
        corrs = [
            float(np.corrcoef(np.arange(len(u.hi)), u.hi)[0, 1])
            for u in ref_units
            if len(u.hi) > 5 and float(np.std(u.hi)) > 1e-9
        ]
        sign = -1.0 if (len(corrs) > 0 and float(np.mean(corrs)) < 0.0) else 1.0
        med_life_ref = float(np.median(ref_lifetimes))

        u_admin_tgt = rng.uniform(0.65, 1.35, size=n)
        u_weib_tgt = rng.weibull(2.0, size=n)
        jit_tgt = rng.normal(0.0, 0.35, size=n)
        if use_pilot:
            u_admin_ref = rng_pilot.uniform(0.65, 1.35, size=n_ref)
            u_weib_ref = rng_pilot.weibull(2.0, size=n_ref)
            jit_ref = rng_pilot.normal(0.0, 0.35, size=n_ref)
        else:
            u_admin_ref, u_weib_ref, jit_ref = u_admin_tgt, u_weib_tgt, jit_tgt

        def _sim_cr(
            scale_param: float,
            us: List[UnitRecord],
            z_pcs: np.ndarray,
            ua: np.ndarray,
            uw: np.ndarray,
            jt: np.ndarray,
        ) -> np.ndarray:
            m_len = len(us)
            rec_mult = np.exp(-1.0 * np.clip(z_pcs, -2.0, 2.0))
            c_admin = (scale_param * med_life_ref) * ua
            c_recall = (1.35 * scale_param * med_life_ref) * uw * rec_mult
            thr_base = -0.35 + 1.35 * scale_param
            c_alarm = np.full(m_len, float("inf"), dtype=np.float64)
            for i, u in enumerate(us):
                hseq = sign * (u.hi - hi_mu) / hi_sd
                if len(hseq) > min_obs_cycles:
                    hit = np.where(hseq[min_obs_cycles:] >= (thr_base + jt[i]))[0]
                    if len(hit) > 0:
                        c_alarm[i] = float(hit[0] + min_obs_cycles + 1)
            c = np.minimum(np.minimum(c_admin, c_recall), c_alarm)
            return np.maximum(np.floor(c), float(min_obs_cycles))

        lo_p, hi_p = 0.05, 5.0
        for _ in range(40):
            mid = 0.5 * (lo_p + hi_p)
            if float(np.mean(_sim_cr(mid, ref_units, pc_ref, u_admin_ref, u_weib_ref, jit_ref) < ref_lifetimes)) > target_censor_rate:
                lo_p = mid
            else:
                hi_p = mid
        c_final = _sim_cr(0.5 * (lo_p + hi_p), units, pc_tgt, u_admin_tgt, u_weib_tgt, jit_tgt)
        return _pack_records(c_final)

    u_admin_tgt = rng.uniform(0.65, 1.35, size=n)
    u_weib_tgt = rng.weibull(2.0, size=n)
    if use_pilot:
        u_admin_ref = rng_pilot.uniform(0.65, 1.35, size=n_ref)
        u_weib_ref = rng_pilot.weibull(2.0, size=n_ref)
    else:
        u_admin_ref, u_weib_ref = u_admin_tgt, u_weib_tgt

    l_mu_ref = float(np.mean(ref_lifetimes))
    l_sd_ref = max(float(np.std(ref_lifetimes)), 1e-6)

    def _get_z_mult(zs: np.ndarray, pcs: np.ndarray, ls: np.ndarray) -> np.ndarray:
        if mechanism == "covariate_dependent":
            return np.exp(-0.45 * np.clip(zs.mean(axis=1), -2.0, 2.0))
        if mechanism == "strong_covariate":
            return np.exp(-1.25 * np.clip(pcs, -2.0, 2.0))
        if mechanism == "informative_state":
            l_std = (ls - l_mu_ref) / l_sd_ref
            return np.exp(0.65 * np.clip(l_std, -2.0, 2.0))
        return np.ones(len(ls), dtype=np.float64)

    z_mult_ref = _get_z_mult(Zs_ref, pc_ref, ref_lifetimes)
    z_mult_tgt = _get_z_mult(Zs_tgt, pc_tgt, lifetimes) if use_pilot else z_mult_ref

    def _draw_c(tau_scale: float, ua: np.ndarray, uw: np.ndarray, zm: np.ndarray) -> np.ndarray:
        c_admin = tau_scale * ua * zm
        c_rand = 1.6 * tau_scale * uw * zm
        c = np.minimum(c_admin, c_rand)
        return np.maximum(np.floor(c), float(min_obs_cycles))

    lo_s = float(min_obs_cycles) * 0.5
    hi_s = float(np.max(ref_lifetimes)) * 4.0
    for _ in range(40):
        mid = 0.5 * (lo_s + hi_s)
        rate = float(np.mean(_draw_c(mid, u_admin_ref, u_weib_ref, z_mult_ref) < ref_lifetimes))
        if rate > target_censor_rate:
            lo_s = mid
        else:
            hi_s = mid
    c_final = _draw_c(0.5 * (lo_s + hi_s), u_admin_tgt, u_weib_tgt, z_mult_tgt)
    return _pack_records(c_final)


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
    """Exact discrete-time Kaplan-Meier censoring survival under 'failures precede censoring at ties'.

    Under Delta_k = I(E_k <= C_k), units failing at cycle t (T_k == t, D_k == 1) exit before
    censoring acts at cycle t, so the exact censoring risk set Y^C_k(t) = I(E_k > t, C_k >= t) is
    (T > t) | ((T == t) & (D == 0)).
    """
    T = np.asarray(durations, dtype=np.float64)
    D = np.asarray(events, dtype=np.int64)
    censor_ind = 1 - D
    uniq_c_times = np.unique(T[censor_ind == 1])
    if len(uniq_c_times) == 0:
        return KMCensoringModel(event_times=np.array([]), surv_after=np.array([]))
    surv = 1.0
    surv_vals = []
    for t in uniq_c_times:
        n_risk = int(np.sum((T > t) | ((T == t) & (censor_ind == 1))))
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
        n_risk = float(np.sum((T > t) | ((T == t) & (c_ind == 1))))
        d_c = float(np.sum((T == t) & (c_ind == 1)))
        surv *= max(0.0, 1.0 - d_c / max(n_risk, 1.0))
        g_r[j] = surv
    return uniq_c, np.broadcast_to(g_r[None, :], (K, M)).copy()


class CoxCensoringModel:
    """Semi-parametric L2-regularized Cox Proportional Hazards model for censoring C | Z.

    Automatically compresses high-dimensional covariates via PCA (max_components <= 3)
    on small calibration fleets (n < 150) to prevent overfitting partial likelihood weights.
    """

    def __init__(self, l2_reg: float = 2.0, max_components: Optional[int] = 3):
        self.l2_reg = l2_reg
        self.max_components = max_components
        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None
        self.beta: Optional[np.ndarray] = None
        self.c_times: np.ndarray = np.array([])
        self.base_dh: np.ndarray = np.array([])

    def _transform_z(self, Z: np.ndarray, fit: bool = False) -> np.ndarray:
        Z_arr = np.asarray(Z, dtype=np.float64)
        if fit:
            Zs = np.clip(self.scaler.fit_transform(Z_arr), -5.0, 5.0)
            n, p = Zs.shape
            if self.max_components is not None and p > self.max_components and n < 150:
                nc = min(self.max_components, p, max(1, n // 8))
                self.pca = PCA(n_components=nc).fit(Zs)
                return np.clip(self.pca.transform(Zs), -5.0, 5.0)
            self.pca = None
            return Zs
        Zs = np.clip(self.scaler.transform(Z_arr), -5.0, 5.0)
        if self.pca is not None:
            return np.clip(self.pca.transform(Zs), -5.0, 5.0)
        return Zs

    def fit(self, durations: np.ndarray, events: np.ndarray, Z: np.ndarray) -> "CoxCensoringModel":
        T = np.asarray(durations, dtype=np.float64)
        c_ind = 1 - np.asarray(events, dtype=np.int64)
        Zs = self._transform_z(Z, fit=True)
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
                at_risk = (T > t) | ((T == t) & (c_ind == 1))
                d_mask = (T == t) & (c_ind == 1)
                d_j = int(d_mask.sum())
                ll += float(eta[d_mask].sum()) - d_j * np.log(float(exp_eta[at_risk].sum()) + 1e-12)
            return -ll / max(int(c_ind.sum()), 1) + 0.5 * self.l2_reg * float(np.dot(b, b)) / max(n, 1)

        res = minimize(neg_pl, np.zeros(p, dtype=np.float64), method="BFGS", options={"maxiter": 60})
        self.beta = res.x
        exp_eta = np.exp(np.clip(Zs @ self.beta, -12.0, 12.0))
        dh = []
        for t in uniq_c:
            at_risk = (T > t) | ((T == t) & (c_ind == 1))
            d_j = float(np.sum((T == t) & (c_ind == 1)))
            denom = float(np.sum(exp_eta[at_risk]))
            dh.append(d_j / max(denom, 1e-12))
        self.c_times = uniq_c
        self.base_dh = np.asarray(dh, dtype=np.float64)
        return self

    def censoring_table(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (c_times, G_right_mat [N, M]) using product-limit survival for exact telescoping."""
        Zs = self._transform_z(Z, fit=False)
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


class DynamicCoxCensoringModel:
    """Time-varying F_{u^-}-predictable L2-regularized Cox PH model for CAR censoring.

    Models dLambda_C(t_j | F_{t_j^-}) = dLambda_0(t_j) * exp(beta^T Phi_k(t_j)),
    where Phi_k(t_j) combines compact PCA-compressed static operating covariates Z_k
    and strictly causal online health indicators observed up to cycle t_j (zero future leakage).
    Produces an exact product-limit survival table G_r(t_j | F_{t_j^-}) preserving Lemma 1 telescoping.
    """

    def __init__(self, l2_reg: float = 4.0, max_z_pcs: int = 1):
        self.l2_reg = l2_reg
        self.max_z_pcs = max_z_pcs
        self.z_scaler = StandardScaler()
        self.f_scaler = StandardScaler()
        self.z_pca: Optional[PCA] = None
        self.beta: Optional[np.ndarray] = None
        self.c_times: np.ndarray = np.array([])
        self.base_dh: np.ndarray = np.array([])

    def _transform_z(self, Z: np.ndarray, fit: bool = False) -> np.ndarray:
        Z_arr = np.asarray(Z, dtype=np.float64)
        if fit:
            Zs = np.clip(self.z_scaler.fit_transform(Z_arr), -4.0, 4.0)
            nc = min(self.max_z_pcs, Zs.shape[1], max(1, len(Z_arr) // 10))
            if Zs.shape[1] > nc:
                self.z_pca = PCA(n_components=nc).fit(Zs)
                return np.clip(self.z_pca.transform(Zs), -4.0, 4.0)
            self.z_pca = None
            return Zs
        Zs = np.clip(self.z_scaler.transform(Z_arr), -4.0, 4.0)
        return np.clip(self.z_pca.transform(Zs), -4.0, 4.0) if self.z_pca is not None else Zs

    @staticmethod
    def _causal_row_idx(cyc_k: Optional[np.ndarray], n_rows: int, t_j: float) -> int:
        if n_rows <= 1:
            return 0
        if cyc_k is not None and len(cyc_k) == n_rows:
            pos = int(np.searchsorted(cyc_k, float(t_j), side="right")) - 1
            return min(max(pos, 0), n_rows - 1)
        return min(int(max(t_j - 1, 0)), n_rows - 1)

    def fit(
        self,
        durations: np.ndarray,
        events: np.ndarray,
        dyn_seqs: List[np.ndarray],
        Z: np.ndarray,
        cyc_seqs: Optional[List[np.ndarray]] = None,
    ) -> "DynamicCoxCensoringModel":
        T = np.asarray(durations, dtype=np.float64)
        c_ind = 1 - np.asarray(events, dtype=np.int64)
        Zp = self._transform_z(Z, fit=True)
        uniq_c = np.unique(T[c_ind == 1])
        self.c_times = uniq_c
        f_dim = dyn_seqs[0].shape[1]
        p_tot = Zp.shape[1] + f_dim
        if len(uniq_c) < 2 or int(c_ind.sum()) < 3:
            self.f_scaler.fit(np.zeros((2, f_dim), dtype=np.float64))
            self.beta = np.zeros(p_tot, dtype=np.float64)
            self.base_dh = np.zeros(len(uniq_c), dtype=np.float64)
            return self

        raw_risk_f, risk_idx_list, d_masks = [], [], []
        for t_j in uniq_c:
            idx_r = np.where((T > t_j) | ((T == t_j) & (c_ind == 1)))[0]
            F_raw = np.vstack([
                dyn_seqs[k][self._causal_row_idx(None if cyc_seqs is None else cyc_seqs[k], len(dyn_seqs[k]), float(t_j))]
                for k in idx_r
            ])
            raw_risk_f.append(F_raw)
            risk_idx_list.append(idx_r)
            d_masks.append((T[idx_r] == t_j) & (c_ind[idx_r] == 1))

        self.f_scaler.fit(np.vstack(raw_risk_f))
        risk_mats = [
            np.hstack([Zp[idx_r], np.clip(self.f_scaler.transform(F_raw), -4.0, 4.0)])
            for idx_r, F_raw in zip(risk_idx_list, raw_risk_f)
        ]

        n_cens = max(int(c_ind.sum()), 1)
        n = max(len(T), 1)

        def neg_pl_and_grad(b: np.ndarray) -> Tuple[float, np.ndarray]:
            ll = 0.0
            grad = np.zeros_like(b)
            for Phi, dm in zip(risk_mats, d_masks):
                eta = np.clip(Phi @ b, -10.0, 10.0)
                e = np.exp(eta)
                se = float(e.sum()) + 1e-12
                dj = int(dm.sum())
                ll += float(eta[dm].sum()) - dj * np.log(se)
                grad += Phi[dm].sum(axis=0) - dj * ((e[:, None] * Phi).sum(axis=0) / se)
            loss = -ll / n_cens + 0.5 * self.l2_reg * float(np.dot(b, b)) / n
            g = -grad / n_cens + self.l2_reg * b / n
            return loss, g

        res = minimize(neg_pl_and_grad, np.zeros(p_tot, dtype=np.float64), jac=True, method="BFGS", options={"maxiter": 60})
        self.beta = res.x
        dh = []
        for Phi, dm in zip(risk_mats, d_masks):
            e = np.exp(np.clip(Phi @ self.beta, -10.0, 10.0))
            dh.append(float(dm.sum()) / max(float(e.sum()), 1e-12))
        self.base_dh = np.asarray(dh, dtype=np.float64)
        return self

    def censoring_table(
        self,
        dyn_seqs: List[np.ndarray],
        Z: np.ndarray,
        cyc_seqs: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        M, N = len(self.c_times), len(Z)
        if M == 0:
            return self.c_times, np.ones((N, 0), dtype=np.float64)
        Zp = self._transform_z(Z, fit=False)
        dh_mat = np.zeros((N, M), dtype=np.float64)
        for j, t_j in enumerate(self.c_times):
            F_raw = np.vstack([
                dyn_seqs[k][self._causal_row_idx(None if cyc_seqs is None else cyc_seqs[k], len(dyn_seqs[k]), float(t_j))]
                for k in range(N)
            ])
            F_dyn = np.clip(self.f_scaler.transform(F_raw), -4.0, 4.0)
            mult = np.exp(np.clip(np.hstack([Zp, F_dyn]) @ self.beta, -10.0, 10.0))
            dh_mat[:, j] = np.minimum(mult * self.base_dh[j], 0.95)
        return self.c_times, np.cumprod(1.0 - dh_mat, axis=1)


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
    m_at_early_cens: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    m_at_T: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact discrete-time Martingale AIPCW influence function psi^DR_k (shape K, Q).

    Supports optional deterministic finite horizon `fixed_tau` matching Eq. (11) / Theorem 3:
      - Let D_tilde_k = D_k * I(T_k <= tau) and T_tilde_k = min(T_k, tau).
      - If D_tilde_k == 1: U_obs[k] / G_hat_l(T_k) - sum_{t_j < T_k, t_j <= tau} m_k(t_j) dLambda_eff_j / G_hat_r(t_j)
      - If D_tilde_k == 0: I(T_k <= tau) * m_k(T_k) / G_hat_r(T_tilde_k) - sum_{t_j <= T_tilde_k} m_k(t_j) dLambda_eff_j / G_hat_r(t_j)
    When `m_at_T` (shape K, Q) is supplied, `m_k(T_k)` at a censored unit's actual censoring duration `T_k <= tau`
    is evaluated directly from `m_at_T[k]` (guaranteeing exact unbiasedness under time-varying `m*` even when `T_k`
    falls strictly between two out-of-fold censoring jump times or before `t_{(1)}`, or when `M == 0`).
    When `m_at_T` is None, `m_k(T_k)` uses the F_{k,u^-}-predictable piecewise-constant step extension from
    `m_at_ctimes[k, j_end - 1]` (or `m_at_early_cens[k]` for `T_k < t_{(1)}` / `M == 0`).
    """
    K, Q = U_obs.shape
    M = len(c_times)
    tau_val = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None

    if M == 0:
        out_m0 = np.zeros((K, Q), dtype=np.float64)
        for k in range(K):
            if tau_val is not None and T[k] > tau_val:
                out_m0[k] = 0.0
            elif D[k] == 1:
                out_m0[k] = U_obs[k]
            else:
                if m_at_T is not None:
                    out_m0[k] = m_at_T[k]
                elif m_at_early_cens is not None:
                    out_m0[k] = m_at_early_cens[k]
                else:
                    out_m0[k] = U_obs[k]
        return out_m0

    G_r = np.maximum(np.asarray(G_right_mat, dtype=np.float64), float(eta))
    G_l = np.hstack([np.ones((K, 1), dtype=np.float64), G_r[:, :-1]])
    dh_eff = np.maximum(0.0, 1.0 - G_r / G_l)
    j_tau = int(np.searchsorted(c_times, tau_val, side="right")) if tau_val is not None else M

    psi = np.zeros((K, Q), dtype=np.float64)
    for k in range(K):
        in_tau = True if tau_val is None else (float(T[k]) <= tau_val)
        d_tilde = 1 if (D[k] == 1 and in_tau) else 0
        if d_tilde == 1:
            j_end = min(int(np.searchsorted(c_times, T[k], side="left")), j_tau)
            g_tk = float(G_r[k, j_end - 1]) if j_end > 0 else 1.0
            val = U_obs[k] / g_tk
            if j_end > 0:
                coeff = dh_eff[k, :j_end] / G_r[k, :j_end]
                val = val - (coeff[:, None] * m_at_ctimes[k, :j_end, :]).sum(axis=0)
            psi[k] = val
        else:
            t_eff = float(T[k]) if in_tau else float(tau_val)
            j_end = min(int(np.searchsorted(c_times, t_eff, side="right")), j_tau)
            if in_tau:
                g_tk_r = float(G_r[k, j_end - 1]) if j_end > 0 else 1.0
                if m_at_T is not None:
                    jump = m_at_T[k] / g_tk_r
                elif j_end > 0:
                    jump = m_at_ctimes[k, j_end - 1, :] / g_tk_r
                else:
                    jump = m_at_early_cens[k] if m_at_early_cens is not None else m_at_ctimes[k, 0, :]
            else:
                jump = np.zeros(Q, dtype=np.float64)
            if j_end > 0:
                coeff = dh_eff[k, :j_end] / G_r[k, :j_end]
                psi[k] = jump - (coeff[:, None] * m_at_ctimes[k, :j_end, :]).sum(axis=0)
            else:
                psi[k] = jump
    return psi


def _fit_censoring_table(
    T: np.ndarray, D: np.ndarray, Z: np.ndarray, censoring_model: str = "km"
) -> Tuple[np.ndarray, np.ndarray]:
    if censoring_model == "cox" and len(T) >= 15 and int((1 - D).sum()) >= 3:
        cox = CoxCensoringModel(l2_reg=2.0).fit(T, D, Z)
        return cox.censoring_table(Z)
    return km_censoring_table(T, D)


def compute_tail_positivity_rate(
    cal_cens: List[CensoredUnitRecord],
    test_lifetimes: np.ndarray,
    eta: float = 0.10,
) -> Tuple[float, float]:
    """Compute empirical identifiable horizon tau_cal = sup{u : G_hat(u) >= eta} and tail exceedance P(E_test > tau_cal)."""
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    c_times, G_r = km_censoring_table(T, D)
    if len(c_times) == 0:
        return float("inf"), 0.0
    valid = c_times[G_r[0] >= float(eta)]
    tau_cal = float(valid[-1]) if len(valid) > 0 else float(c_times[0])
    return tau_cal, float(np.mean(np.asarray(test_lifetimes, dtype=np.float64) > tau_cal))


def estimate_calibration_tail_prob(
    cal_cens: List[CensoredUnitRecord],
    eta: float = 0.10,
) -> Tuple[float, float]:
    """Leak-free calibration-only estimate of tail mass p_tail = P(E > tau_cal) via KM survival S_E(tau_cal).

    Uses ONLY calibration durations and failure indicators (T_k, Delta_k) — zero test-set access.
    Returns (tau_cal, p_tail_cal) where p_tail_cal == 0.0 identically under zero censoring.
    """
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    c_times, G_r = km_censoring_table(T, D)
    if len(c_times) == 0:
        return float("inf"), 0.0
    valid = c_times[G_r[0] >= float(eta)]
    tau_cal = float(valid[-1]) if len(valid) > 0 else float(c_times[0])
    ev_times = np.unique(T[D == 1])
    surv_e = 1.0
    for t in ev_times:
        if t > tau_cal:
            break
        n_risk = float(np.sum(T >= t))
        d_ev = float(np.sum((T == t) & (D == 1)))
        if n_risk > 0:
            surv_e *= max(0.0, 1.0 - d_ev / n_risk)
    return tau_cal, float(np.clip(surv_e, 0.0, 0.50))


def calibrate_gamma_robust_dr(
    T: np.ndarray,
    D: np.ndarray,
    U_obs: np.ndarray,
    m_at_ctimes: np.ndarray,
    c_times: np.ndarray,
    G_right_mat: np.ndarray,
    grid: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 1.0,
    eta: float = 0.10,
    mad_at_ctimes: Optional[np.ndarray] = None,
    one_sided_ipcw: bool = False,
    bound_mode: Optional[str] = None,
    point_estimator: str = "aipcw",
    penalty_m: Optional[np.ndarray] = None,
    m_at_T: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Gamma-Robust MNAR Sensitivity Martingale/IPCW Conformal Calibrator (Theorem 7).

    Explicitly decouples `point_estimator` ("aipcw" vs. pure zero-augmentation "ipcw") from the
    sensitivity envelope `bound_mode` and conditional moment `penalty_m`:
      - "sharp_lp": Relaxed single-step Frechet-Hoeffding LP bound under E[rho]=1, E[U]=m:
          b_LP(Gamma, m) = min{(1 - Gamma^{-1}) * m, (Gamma - 1) * (1 - m)}.
      - "sharp_lp_hazard_cap": Discrete hazard-probability-constrained single-step LP supremum
          enforcing rho * h_obs <= 1:
          b*_disc(Gamma, m, h_obs) = min{(1 - Gamma^{-1}) * m, (min{Gamma, 1 / h_obs} - 1) * (1 - m)}.
      - "dr_centered": Centered Bernoulli MAD bound sinh(log Gamma) * 2 * m * (1 - m).
      - "ipcw_uncentered_m": One-sided uncentered m-bound (1 - Gamma^{-1}) * m.
      - "outcome_free_opt": Sharp m-free relaxed LP maximum (Gamma - 1) / (Gamma + 1).
      - "outcome_free_ipcw": One-sided m-free IPCW bound (1 - Gamma^{-1}) * 1.
    Returns (q_hat_gamma, f_gamma_iso, sens_penalty).
    """
    if point_estimator not in {"aipcw", "ipcw"}:
        raise ValueError(f"Unknown point_estimator: {point_estimator!r}")
    K, Q = U_obs.shape
    if point_estimator == "ipcw":
        m_pt = np.zeros_like(m_at_ctimes)
        m_T_pt = np.zeros((K, Q), dtype=np.float64)
    else:
        m_pt = m_at_ctimes
        m_T_pt = m_at_T
    psi = martingale_aipcw_unit_values(
        T, D, U_obs, m_pt, c_times, G_right_mat, eta=eta, fixed_tau=fixed_tau, m_at_T=m_T_pt
    )
    f_raw = np.mean(psi, axis=0)
    g_val = float(gamma)
    if len(c_times) == 0 or g_val <= 1.0 + 1e-12:
        f_iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(
            np.arange(Q), f_raw * (K / (K + 1.0))
        )
        idx = int(np.searchsorted(f_iso, 1.0 - alpha, side="left"))
        q_hat = float(grid[idx]) if idx < Q else float("inf")
        return q_hat, f_iso, np.zeros(Q, dtype=np.float64)

    G_r = np.maximum(np.asarray(G_right_mat, dtype=np.float64), float(eta))
    G_l = np.hstack([np.ones((K, 1), dtype=np.float64), G_r[:, :-1]])
    dh_eff = np.maximum(0.0, 1.0 - G_r / G_l)
    tau_val = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    at_risk = ((T[:, None] > c_times[None, :]) | ((T[:, None] == c_times[None, :]) & (D[:, None] == 0))).astype(np.float64)
    if tau_val is not None:
        at_risk = at_risk * (c_times[None, :] <= tau_val).astype(np.float64)
    m_pen_src = m_at_ctimes if penalty_m is None else penalty_m
    m_clip = np.clip(m_pen_src, 0.0, 1.0)

    mode = bound_mode
    if mode is None:
        mode = "ipcw_uncentered_m" if one_sided_ipcw else "dr_centered"

    if mode == "sharp_lp":
        pointwise_pen = np.minimum((1.0 - 1.0 / g_val) * m_clip, (g_val - 1.0) * (1.0 - m_clip))
    elif mode == "sharp_lp_hazard_cap":
        rho_hi = np.minimum(g_val, 1.0 / np.maximum(dh_eff, 1e-12))[:, :, None]
        pointwise_pen = np.minimum((1.0 - 1.0 / g_val) * m_clip, np.maximum(rho_hi - 1.0, 0.0) * (1.0 - m_clip))
    elif mode == "outcome_free_opt":
        pointwise_pen = np.full_like(m_clip, (g_val - 1.0) / (g_val + 1.0))
    elif mode == "outcome_free_ipcw":
        pointwise_pen = np.full_like(m_clip, 1.0 - 1.0 / g_val)
    elif mode == "ipcw_uncentered_m":
        eff_m = m_clip if mad_at_ctimes is None else np.maximum(np.asarray(mad_at_ctimes, dtype=np.float64), 0.0)
        pointwise_pen = (1.0 - 1.0 / g_val) * eff_m
    elif mode == "dr_centered":
        mad_eff = (2.0 * m_clip * (1.0 - m_clip)) if mad_at_ctimes is None else np.maximum(np.asarray(mad_at_ctimes, dtype=np.float64), 0.0)
        pointwise_pen = ((g_val ** 2 - 1.0) / (2.0 * g_val)) * mad_eff
    else:
        raise ValueError(f"Unknown bound_mode: {mode!r}")

    sens_penalty = np.mean(
        np.sum((at_risk * dh_eff / G_r)[:, :, None] * pointwise_pen, axis=1), axis=0
    )
    f_adj = (f_raw - sens_penalty) * (K / (K + 1.0))
    f_iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), f_adj)
    idx = int(np.searchsorted(f_iso, 1.0 - alpha, side="left"))
    q_hat = float(grid[idx]) if idx < Q else float("inf")
    return q_hat, f_iso, sens_penalty


def calibrate_csa_cutoff(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    alpha: float = 0.10,
    cutoff_quantile: float = 0.35,
) -> Tuple[float, float]:
    """Oracle Type-I cutoff adaptation of Candes, Lei & Ren (2023) CSA baseline.

    Uses simulator censoring times C_k to set c0 = quantile(C_k, cutoff_quantile), retains uncensored
    units with C_k >= c0 (falling back to all uncensored units if < 4 pass), and applies floored KM
    IPCW weights 1 / max(G_hat_KM(E_k), 0.10) to global symmetric two-sided and one-sided scores.
    """
    c_times_all = np.array([cu.censor_time for cu in cal_cens if np.isfinite(cu.censor_time)], dtype=np.float64)
    if len(c_times_all) == 0:
        s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
        s_1s = cb_unc.q_lo_1s - cb_unc.y_true
        u_eq = {u: 1.0 for u in np.unique(cb_unc.unit_ids)}
        return (
            calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True),
            calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True),
        )
    c0 = float(np.quantile(c_times_all, cutoff_quantile))
    keep_uids = {cu.base.unit_id for cu in cal_cens if cu.event == 1 and cu.censor_time >= c0}
    if len(keep_uids) < 4:
        keep_uids = {cu.base.unit_id for cu in cal_cens if cu.event == 1}
    m = np.isin(cb_unc.unit_ids, list(keep_uids))
    s_sym = np.maximum(cb_unc.q_lo_2s[m] - cb_unc.y_true[m], cb_unc.y_true[m] - cb_unc.q_hi_2s[m])
    s_1s = cb_unc.q_lo_1s[m] - cb_unc.y_true[m]
    wmap, _, _ = compute_unit_ipcw_weights(cal_cens, eta_floor=0.10)
    return (
        calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids[m], wmap, alpha, finite_fallback=True),
        calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids[m], wmap, alpha, finite_fallback=True),
    )


def calibrate_adaptive_csa(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    alpha: float = 0.10,
    eta_floor: float = 0.10,
    use_cox: bool = False,
) -> Tuple[float, float]:
    """Adaptive cutoff Conformalized Survival Analysis (Gui, Hore, Ren & Barber, Biometrika 2024).

    Adaptively selects cutoff c0 across candidate censoring quantiles {0.10, 0.20, 0.30, 0.40, 0.50}
    to maximize interval efficiency (smallest IPCW symmetric conformal quantile) subject to preserving
    at least max(4, ceil(0.35 * K_u)) uncensored calibration units.
    """
    c_times_all = np.array([cu.censor_time for cu in cal_cens if np.isfinite(cu.censor_time)], dtype=np.float64)
    if len(c_times_all) == 0:
        s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
        s_1s = cb_unc.q_lo_1s - cb_unc.y_true
        u_eq = {u: 1.0 for u in np.unique(cb_unc.unit_ids)}
        return (
            calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True),
            calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, u_eq, alpha, finite_fallback=True),
        )
    wmap, _, _ = compute_unit_ipcw_weights(cal_cens, eta_floor=eta_floor, use_cox=use_cox)
    n_unc_tot = sum(1 for cu in cal_cens if cu.event == 1)
    min_keep = max(4, int(np.ceil(0.35 * n_unc_tot)))
    best_q2, best_q1 = float("inf"), float("inf")
    for cq in (0.10, 0.20, 0.30, 0.40, 0.50):
        c0 = float(np.quantile(c_times_all, cq))
        keep_uids = {cu.base.unit_id for cu in cal_cens if cu.event == 1 and cu.censor_time >= c0}
        if len(keep_uids) < min_keep:
            continue
        m = np.isin(cb_unc.unit_ids, list(keep_uids))
        s_sym = np.maximum(cb_unc.q_lo_2s[m] - cb_unc.y_true[m], cb_unc.y_true[m] - cb_unc.q_hi_2s[m])
        s_1s = cb_unc.q_lo_1s[m] - cb_unc.y_true[m]
        q2 = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids[m], wmap, alpha, finite_fallback=True)
        q1 = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids[m], wmap, alpha, finite_fallback=True)
        if q2 < best_q2:
            best_q2, best_q1 = q2, q1
    if not np.isfinite(best_q2):
        return calibrate_csa_cutoff(cal_cens, cb_unc, alpha=alpha, cutoff_quantile=0.35)
    return float(best_q2), float(best_q1)


def calibrate_cell_weighted_cp(
    cb_unc,
    alpha: float = 0.10,
) -> Tuple[float, float]:
    """Dispersion-length-weighted complete-case adaptation inspired by Cell-Weighted CP (Kalam et al., 2026).

    Weights uncensored calibration units inversely by local native interval dispersion and lifetime
    heterogeneity (complete-case weighted quantile, no right-censoring correction).
    """
    uniq = np.unique(cb_unc.unit_ids)
    if len(uniq) == 0:
        return 0.0, 0.0
    wmap: Dict[str, float] = {}
    for u in uniq:
        m = cb_unc.unit_ids == u
        wid_u = float(np.mean(np.maximum(cb_unc.q_hi_2s[m] - cb_unc.q_lo_2s[m], 1.0)))
        len_u = float(max(int(np.sum(m)), 1))
        # Inverse dispersion-length stability weight normalized across units
        wmap[str(u)] = 1.0 / np.sqrt(wid_u * np.sqrt(len_u))
    vals = np.array(list(wmap.values()), dtype=np.float64)
    mean_v = float(max(np.mean(vals), 1e-12))
    wmap = {k: float(np.clip(v / mean_v, 0.25, 4.0)) for k, v in wmap.items()}
    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true
    q2 = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, wmap, alpha, finite_fallback=True)
    q1 = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, wmap, alpha, finite_fallback=True)
    return float(q2), float(q1)


def calibrate_similarity_cp(
    cal_unc_units: List[UnitRecord],
    cb_unc,
    te_units: List[UnitRecord],
    te_b,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data-driven RBF operating-similarity adaptation inspired by Similarity-Calibrated CP (Busico, 2027).

    Replaces physics-derived dimensionless coordinates with RBF operating-condition similarity
    kappa(Z_test(t), Z_k) over uncensored calibration units using strictly causal prefix descriptors
    on early cycles t < 10 (zero lookahead).
    """
    if len(cal_unc_units) == 0:
        return te_b.q_lo_2s.copy(), te_b.q_hi_2s.copy(), te_b.q_lo_1s.copy()
    Z_cal = np.vstack([u.cond_vec for u in cal_unc_units])
    Z_te = np.vstack([u.cond_vec for u in te_units])
    sc = StandardScaler().fit(Z_cal)
    Zc = np.clip(sc.transform(Z_cal), -4.0, 4.0)
    Zt = np.clip(sc.transform(Z_te), -4.0, 4.0)
    d2_cc = np.sum((Zc[:, None, :] - Zc[None, :, :]) ** 2, axis=2)
    pos = d2_cc[d2_cc > 0]
    bw = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1.0)
    K_tc = np.exp(-0.5 * np.sum((Zt[:, None, :] - Zc[None, :, :]) ** 2, axis=2) / bw)

    s_sym = np.maximum(cb_unc.q_lo_2s - cb_unc.y_true, cb_unc.y_true - cb_unc.q_hi_2s)
    s_1s = cb_unc.q_lo_1s - cb_unc.y_true
    cal_uids = [u.unit_id for u in cal_unc_units]

    lo2_out = te_b.q_lo_2s.copy()
    hi2_out = te_b.q_hi_2s.copy()
    lo1_out = te_b.q_lo_1s.copy()
    for j, tu in enumerate(te_units):
        w_vec = np.maximum(K_tc[j], 1e-6)
        wmap = {uid: float(w_vec[i]) for i, uid in enumerate(cal_uids)}
        q2_j = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, wmap, alpha, finite_fallback=True)
        q1_j = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, wmap, alpha, finite_fallback=True)
        m = te_b.unit_ids == tu.unit_id
        m_ge10 = m & (te_b.cycles >= 10.0)
        if np.any(m_ge10):
            lo2_out[m_ge10] = np.maximum(0.0, te_b.q_lo_2s[m_ge10] - q2_j)
            hi2_out[m_ge10] = np.maximum(lo2_out[m_ge10], te_b.q_hi_2s[m_ge10] + q2_j)
            lo1_out[m_ge10] = np.maximum(0.0, te_b.q_lo_1s[m_ge10] - q1_j)
        m_lt10_idx = np.where(m & (te_b.cycles < 10.0))[0]
        for r_idx in m_lt10_idx:
            c_t = float(te_b.cycles[r_idx])
            z_raw_t = tu.causal_cond_vec(c_t) if hasattr(tu, "causal_cond_vec") else tu.cond_vec
            z_sc_t = np.clip(sc.transform(z_raw_t[None, :])[0], -4.0, 4.0)
            w_t = np.maximum(np.exp(-0.5 * np.sum((z_sc_t[None, :] - Zc) ** 2, axis=1) / bw), 1e-6)
            wmap_t = {uid: float(w_t[i]) for i, uid in enumerate(cal_uids)}
            q2_t = calibrate_ipcw_unit_cp(s_sym, cb_unc.unit_ids, wmap_t, alpha, finite_fallback=True)
            q1_t = calibrate_ipcw_unit_cp(s_1s, cb_unc.unit_ids, wmap_t, alpha, finite_fallback=True)
            lo2_out[r_idx] = max(0.0, float(te_b.q_lo_2s[r_idx]) - q2_t)
            hi2_out[r_idx] = max(float(lo2_out[r_idx]), float(te_b.q_hi_2s[r_idx]) + q2_t)
            lo1_out[r_idx] = max(0.0, float(te_b.q_lo_1s[r_idx]) - q1_t)
    return lo2_out, hi2_out, lo1_out


def calibrate_km_prefix_impute_cqr(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    alpha: float = 0.10,
    rul_cap: Optional[float] = None,
    n_folds: int = 5,
) -> Tuple[float, float, float]:
    """Same-information adaptive out-of-fold observed-prefix Kaplan-Meier residual-life imputation CQR baseline.

    Uses the exact same observable data as DR-SurvUnit across all K calibration units:
      - Uncensored units (Delta_k == 1): exact observed nonconformity scores on {1..E_k}.
      - Censored units (Delta_k == 0) in fold v: uses observed pre-censoring prefix {1..C_k} plus
        strictly out-of-fold Kaplan-Meier conditional mean residual life fitted on I_{-v}
        (with constant average-hazard exponential tail completion beyond max_{i in I_{-v}} T_i when S_hat_E(max T) > 0),
        yielding imputed prefix RUL Y_hat_{k,t} = min(rul_cap, C_k + e_hat^{(-v)}_KM(C_k) - t).
    Computes equal-unit asymmetric conformal quantiles (q_lo2, q_hi2, q_lo1) over all K units.
    """
    K = len(cal_cens)
    if K == 0:
        return 0.0, 0.0, 0.0
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    fold_ids = _make_stratified_folds(T, D, n_folds=n_folds) if K >= 4 else np.zeros(K, dtype=np.int64)
    V = int(np.max(fold_ids)) + 1

    # Precompute out-of-fold discrete KM survival grid S_E(u) = P(E > u) and geometric tail hazard per fold v.
    # For K >= 4, uses 5-fold stratified OOF; for K < 4 small-sample degenerate inputs, falls back to full sample.
    oof_km: Dict[int, Tuple[np.ndarray, int, float]] = {}
    for v in range(V):
        tr_m = (fold_ids != v) if V > 1 else np.ones(K, dtype=bool)
        if not np.any(tr_m):
            tr_m = np.ones(K, dtype=bool)
        T_tr, D_tr = T[tr_m], D[tr_m]
        max_t = int(max(np.max(T_tr), 1.0))
        s_grid = np.ones(max_t + 1, dtype=np.float64)
        surv = 1.0
        for u in range(1, max_t + 1):
            n_r = float(np.sum(T_tr >= float(u)))
            d_e = float(np.sum((T_tr == float(u)) & (D_tr == 1)))
            if n_r > 0.0 and d_e > 0.0:
                surv *= max(0.0, 1.0 - d_e / n_r)
            s_grid[u] = surv
        avg_haz = float(np.clip(float(np.sum(D_tr == 1)) / max(float(np.sum(T_tr)), 1.0), 1e-3, 1.0))
        oof_km[v] = (s_grid, max_t, 1.0 / avg_haz)

    s_lo_all, s_hi_all, s_1s_all, uids_all = [], [], [], []
    wmap: Dict[str, float] = {}
    for k, cu in enumerate(cal_cens):
        uid = cu.base.unit_id
        wmap[uid] = 1.0
        if cu.event == 1:
            m = cb_unc.unit_ids == uid
            if not np.any(m):
                continue
            yt = cb_unc.y_true[m]
            qlo = cb_unc.q_lo_2s[m]
            qhi = cb_unc.q_hi_2s[m]
            q1 = cb_unc.q_lo_1s[m]
        else:
            m = cb_all.unit_ids == uid
            if not np.any(m):
                continue
            s_grid, max_t, tail_mean = oof_km[int(fold_ids[k])]
            c_int = max(int(round(cu.observed_duration)), 1)
            # Exact discrete mean residual life E[E - c | E > c] = sum_{u=c}^{inf} S_E(u) / S_E(c),
            # using geometric survival continuation S_E(u) = S_E(max_t) * (1 - h)^{u - max_t} for u > max_t
            # (so sum_{u=max_t}^{inf} S_E(u) = S_E(max_t) / h = S_E(max_t) * tail_mean).
            if c_int < max_t and float(s_grid[c_int]) > 1e-12:
                s_c = float(s_grid[c_int])
                rem_area = float(np.sum(s_grid[c_int:max_t])) + float(s_grid[max_t]) * tail_mean
                e_res = rem_area / s_c
            else:
                e_res = tail_mean
            e_imp = float(cu.observed_duration) + e_res
            yt = np.maximum(e_imp - cb_all.cycles[m], 0.0)
            if rul_cap is not None:
                yt = np.minimum(yt, float(rul_cap))
            qlo = cb_all.q_lo_2s[m]
            qhi = cb_all.q_hi_2s[m]
            q1 = cb_all.q_lo_1s[m]
        s_lo_all.append(qlo - yt)
        s_hi_all.append(yt - qhi)
        s_1s_all.append(q1 - yt)
        uids_all.append(np.full(len(yt), uid, dtype=object))

    if not s_lo_all:
        return 0.0, 0.0, 0.0
    u_cat = np.concatenate(uids_all)
    q_lo2 = calibrate_ipcw_unit_cp(np.concatenate(s_lo_all), u_cat, wmap, alpha / 2.0, finite_fallback=True)
    q_hi2 = calibrate_ipcw_unit_cp(np.concatenate(s_hi_all), u_cat, wmap, alpha / 2.0, finite_fallback=True)
    q_1s = calibrate_ipcw_unit_cp(np.concatenate(s_1s_all), u_cat, wmap, alpha, finite_fallback=True)
    return float(q_lo2), float(q_hi2), float(q_1s)


def _make_stratified_folds(T: np.ndarray, D: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Deterministic stratified V-fold unit assignment balanced by event indicator and duration."""
    K = len(T)
    V = min(int(n_folds), max(2, int(np.sum(D == 1))))
    fold_ids = np.zeros(K, dtype=np.int64)
    for ev_val in (0, 1):
        ev_idx = np.where(D == ev_val)[0]
        ev_idx = ev_idx[np.argsort(T[ev_idx], kind="mergesort")]
        for pos, idx_k in enumerate(ev_idx):
            fold_ids[idx_k] = pos % V
    return fold_ids


def _make_random_folds(K: int, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Strictly data-independent random V-fold unit assignment (matching Theorems 3, 4, 6, 7)."""
    V = min(int(n_folds), max(2, K // 2))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(K)
    fold_ids = np.zeros(K, dtype=np.int64)
    for pos, idx_k in enumerate(perm):
        fold_ids[idx_k] = pos % V
    return fold_ids


def _precompute_dr_kernel_context(
    cal_cens: List[CensoredUnitRecord],
    cb_all,
    cal_stages_all: Optional[np.ndarray],
    eta: float = 0.10,
    censoring_model: str = "km",
    rul_cap: Optional[float] = None,
    n_folds: int = 5,
    outcome_model: str = "rf_prox",
    strict_theory: bool = False,
    fold_seed: int = 42,
) -> Dict:
    """Precompute STRICT V-fold cross-fitted nuisance context for BOTH G_hat^{(-v)} and m_hat^{(-v)}.

    When `strict_theory=True`, uses strictly data-independent random V-fold splitting (`_make_random_folds`).
    When `strict_theory=False` (practical small-sample mode), uses `(D, T)`-stratified folds.
    """
    K = len(cal_cens)
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])

    unit_rows = {}
    dyn_seqs_all = []
    for k, cu in enumerate(cal_cens):
        uid = cu.base.unit_id
        m = cb_all.unit_ids == uid
        cyc_k = cb_all.cycles[m]
        yp_k = cb_all.y_point[m]
        wid_k = cb_all.q_hi_2s[m] - cb_all.q_lo_2s[m]
        qh_k = cb_all.q_hi_2s[m]
        st_k = cal_stages_all[m] if cal_stages_all is not None else np.zeros(int(np.sum(m)), dtype=np.int64)
        unit_rows[k] = (cyc_k, yp_k, wid_k, qh_k, st_k)
        u_cyc = cu.truncated_record.cycles
        if len(cu.truncated_record.hi) > 0 and len(u_cyc) > 0:
            idx_hi = np.clip(np.searchsorted(u_cyc, cyc_k), 0, len(cu.truncated_record.hi) - 1)
            hi_k = cu.truncated_record.hi[idx_hi]
        else:
            hi_k = np.zeros(len(cyc_k), dtype=np.float64)
        dyn_seqs_all.append(np.column_stack([hi_k, yp_k]))

    has_censoring = int(np.sum(D == 0)) > 0
    if not has_censoring:
        return {
            "K": K, "T": T, "D": D, "has_censoring": False, "unit_rows": unit_rows,
            "folds": [], "oof_g_at_T": np.ones(K, dtype=np.float64), "censoring_model": censoring_model,
            "fold_ids": np.zeros(K, dtype=np.int64), "positivity_clip_frac": 0.0,
            "strict_theory": bool(strict_theory),
        }

    fold_ids = (
        _make_random_folds(K, n_folds=n_folds, seed=fold_seed)
        if strict_theory
        else _make_stratified_folds(T, D, n_folds=n_folds)
    )
    V = int(np.max(fold_ids)) + 1
    folds = []
    oof_g_at_T = np.ones(K, dtype=np.float64)
    n_pos_clipped = 0

    for v in range(V):
        val_idx = np.where(fold_ids == v)[0]
        tr_idx = np.where(fold_ids != v)[0]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue
        T_tr, D_tr, Z_tr = T[tr_idx], D[tr_idx], Z[tr_idx]
        T_va, D_va, Z_va = T[val_idx], D[val_idx], Z[val_idx]

        scaler_z = StandardScaler().fit(Z_tr)
        Zs_tr = np.clip(scaler_z.transform(Z_tr), -4.0, 4.0)
        Zs_va = np.clip(scaler_z.transform(Z_va), -4.0, 4.0)

        if censoring_model == "dyn_cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
            cyc_tr = [unit_rows[int(i)][0] for i in tr_idx]
            cyc_va = [unit_rows[int(i)][0] for i in val_idx]
            dcox = DynamicCoxCensoringModel(l2_reg=4.0, max_z_pcs=1).fit(
                T_tr, D_tr, [dyn_seqs_all[int(i)] for i in tr_idx], Z_tr, cyc_seqs=cyc_tr
            )
            c_times, G_r_tr = dcox.censoring_table([dyn_seqs_all[int(i)] for i in tr_idx], Z_tr, cyc_seqs=cyc_tr)
            _, G_r_va = dcox.censoring_table([dyn_seqs_all[int(i)] for i in val_idx], Z_va, cyc_seqs=cyc_va)
        elif censoring_model == "cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
            cox = CoxCensoringModel(l2_reg=2.0, max_components=3).fit(T_tr, D_tr, Z_tr)
            c_times, G_r_tr = cox.censoring_table(Z_tr)
            _, G_r_va = cox.censoring_table(Z_va)
        else:
            c_times, G_r_tr = km_censoring_table(T_tr, D_tr)
            G_r_va = (
                np.broadcast_to(G_r_tr[0:1, :], (len(val_idx), len(c_times))).copy()
                if len(c_times) > 0
                else np.ones((len(val_idx), 0), dtype=np.float64)
            )

        M = len(c_times)
        if M == 0:
            unc_orig_m0 = tr_idx[D_tr == 1] if np.any(D_tr == 1) else tr_idx
            folds.append({
                "val_idx": val_idx, "tr_idx": tr_idx, "c_times": c_times,
                "G_r_va": G_r_va, "weights_per_j": [], "donors_orig_per_j": [],
                "fallback_donors_orig": unc_orig_m0,
            })
            continue

        for pi, k_orig in enumerate(val_idx):
            je_r = int(np.searchsorted(c_times, T_va[pi], side="right")) - 1
            raw_g = float(G_r_va[pi, je_r]) if je_r >= 0 else 1.0
            oof_g_at_T[int(k_orig)] = raw_g
            if raw_g <= float(eta) + 1e-12:
                n_pos_clipped += 1

        G_r_tr_safe = np.maximum(G_r_tr, float(eta))
        g_tr_w = np.ones(len(tr_idx), dtype=np.float64)
        for pi in range(len(tr_idx)):
            je = int(np.searchsorted(c_times, T_tr[pi], side="left"))
            g_tr_w[pi] = 1.0 / (float(G_r_tr_safe[pi, je - 1]) if je > 0 else 1.0)

        unc_tr = (D_tr == 1)

        def _live_feats(idxs: np.ndarray, t_ref: float) -> np.ndarray:
            f = np.zeros((len(idxs), 3), dtype=np.float64)
            for pi, k_orig in enumerate(idxs):
                cyc, yp, wid, qh, _ = unit_rows[int(k_orig)]
                t_eff = min(float(t_ref), float(T[int(k_orig)]))
                om = cyc <= t_eff
                if np.any(om):
                    f[pi, 0] = yp[om][-1]
                    f[pi, 1] = wid[om][-1]
                    ymin = np.maximum(t_eff - cyc[om], 0.0)
                    if rul_cap is not None:
                        ymin = np.minimum(ymin, float(rul_cap))
                    f[pi, 2] = float(np.mean(np.maximum(ymin - qh[om], 0.0)))
            return f

        def _build_joint_feats(t_ref: float) -> Tuple[np.ndarray, np.ndarray]:
            f_tr = _live_feats(tr_idx, t_ref)
            f_va = _live_feats(val_idx, t_ref)
            ar_tr = T_tr >= t_ref
            if int(ar_tr.sum()) >= 2:
                mu = f_tr[ar_tr].mean(axis=0)
                sd = np.maximum(f_tr[ar_tr].std(axis=0), 1e-6)
                fn_tr = np.clip((f_tr - mu) / sd, -4.0, 4.0)
                fn_va = np.clip((f_va - mu) / sd, -4.0, 4.0)
            else:
                fn_tr, fn_va = np.zeros_like(f_tr), np.zeros_like(f_va)
            return np.hstack([Zs_tr, fn_tr]), np.hstack([Zs_va, fn_va])

        # For rf_prox DML: fit ExtraTrees leaf-proximity kernels at <= 8 causal knots t_{(j_r)} <= t_{(j)}
        knot_sim_cache: Dict[int, np.ndarray] = {}
        if outcome_model == "rf_prox":
            n_knots = min(M, 8)
            knot_indices = np.unique(np.linspace(0, M - 1, n_knots, dtype=int))
            unc_local_all = np.where(unc_tr)[0]
            # Strictly out-of-fold multi-output target on uncensored donors: [log(1+T_i), residual_proxy_i]
            y_rf_all = np.zeros((len(tr_idx), 2), dtype=np.float64)
            y_rf_all[unc_local_all, 0] = np.log1p(T_tr[unc_local_all])
            for il in unc_local_all:
                cyc_i, yp_i, _, _, _ = unit_rows[int(tr_idx[il])]
                if len(cyc_i) > 0:
                    y_true_i = np.maximum(T_tr[il] - cyc_i, 0.0)
                    if rul_cap is not None:
                        y_true_i = np.minimum(y_true_i, float(rul_cap))
                    y_rf_all[il, 1] = float(np.mean(y_true_i - yp_i))
            if len(unc_local_all) >= 2:
                mu_y = y_rf_all[unc_local_all].mean(axis=0)
                sd_y = np.maximum(y_rf_all[unc_local_all].std(axis=0), 1e-6)
                y_rf_all[unc_local_all] = (y_rf_all[unc_local_all] - mu_y) / sd_y

            for kj in knot_indices:
                t_k = float(c_times[int(kj)])
                Ft_tr_k, Ft_va_k = _build_joint_feats(t_k)
                d_loc = unc_tr & (T_tr > t_k)
                if int(d_loc.sum()) < 6:
                    d_loc = unc_tr
                d_idx = np.where(d_loc)[0]
                if len(d_idx) >= 6:
                    rf = ExtraTreesRegressor(
                        n_estimators=40,
                        max_depth=4,
                        min_samples_leaf=max(2, len(d_idx) // 8),
                        random_state=42 + v * 97 + int(kj),
                        n_jobs=1,
                    )
                    rf.fit(Ft_tr_k[d_idx], y_rf_all[d_idx], sample_weight=g_tr_w[d_idx])
                    leaves_tr = rf.apply(Ft_tr_k)   # (n_tr, B)
                    leaves_va = rf.apply(Ft_va_k)   # (n_va, B)
                    B = leaves_tr.shape[1]
                    K_vt = np.zeros((len(val_idx), len(tr_idx)), dtype=np.float64)
                    for b in range(B):
                        eq = (leaves_va[:, b : b + 1] == leaves_tr[None, :, b]).astype(np.float64)
                        K_vt += eq
                    K_vt /= float(B)
                else:
                    d2_tr = np.sum((Ft_tr_k[:, None, :] - Ft_tr_k[None, :, :]) ** 2, axis=2)
                    pos_d2 = d2_tr[d2_tr > 0]
                    bw = max(float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0, 1.0)
                    K_vt = np.exp(-0.5 * np.sum((Ft_va_k[:, None, :] - Ft_tr_k[None, :, :]) ** 2, axis=2) / bw)
                knot_sim_cache[int(kj)] = K_vt

        weights_per_j = []
        donors_orig_per_j = []
        knot_keys_sorted = sorted(knot_sim_cache.keys()) if knot_sim_cache else []
        for j, t_j in enumerate(c_times):
            if outcome_model == "rf_prox" and knot_keys_sorted:
                # Strictly causal knot lookup: largest knot index kj <= j (so t_{(kj)} <= t_{(j)})
                pos_k = int(np.searchsorted(knot_keys_sorted, j, side="right")) - 1
                kj_use = knot_keys_sorted[max(0, pos_k)]
                K_vt = knot_sim_cache[kj_use]
            else:
                Ft_tr, Ft_va = _build_joint_feats(float(t_j))
                d2_tr = np.sum((Ft_tr[:, None, :] - Ft_tr[None, :, :]) ** 2, axis=2)
                pos_d2 = d2_tr[d2_tr > 0]
                bw = max(float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0, 1.0)
                d2_vt = np.sum((Ft_va[:, None, :] - Ft_tr[None, :, :]) ** 2, axis=2)
                K_vt = np.exp(-0.5 * d2_vt / bw)

            donors_local = unc_tr & (T_tr > t_j)
            if int(donors_local.sum()) < 3:
                ui = np.where(unc_tr)[0]
                if len(ui) > 0:
                    top = ui[np.argsort(T_tr[ui])[-min(3, len(ui)):]]
                    donors_local = np.zeros(len(tr_idx), dtype=bool)
                    donors_local[top] = True
                else:
                    donors_local = np.ones(len(tr_idx), dtype=bool)
            W_j = K_vt[:, donors_local] * g_tr_w[None, donors_local]
            W_s = W_j.sum(axis=1, keepdims=True)
            zr = W_s[:, 0] < 1e-12
            if np.any(zr):
                W_j[zr] = g_tr_w[None, donors_local]
                W_s = W_j.sum(axis=1, keepdims=True)
            weights_per_j.append(W_j / W_s)
            donors_orig_per_j.append(tr_idx[donors_local])

        # Also precompute out-of-fold donor weights at each validation unit's exact duration T_va[pi]
        # (ensuring exact Eq. (11) evaluation even when T_va[pi] falls between training censoring jumps)
        val_T_weights = []
        val_T_donors_orig = []
        for pi in range(len(val_idx)):
            t_v = float(T_va[pi])
            j_eq = np.where(np.isclose(c_times, t_v, atol=1e-12))[0]
            if len(j_eq) > 0:
                jj = int(j_eq[0])
                val_T_weights.append(weights_per_j[jj][pi])
                val_T_donors_orig.append(donors_orig_per_j[jj])
            else:
                if outcome_model == "rf_prox" and knot_keys_sorted:
                    j_le = int(np.searchsorted(c_times, t_v, side="right")) - 1
                    pos_k = int(np.searchsorted(knot_keys_sorted, max(j_le, 0), side="right")) - 1
                    kj_use = knot_keys_sorted[max(0, pos_k)]
                    k_row = knot_sim_cache[kj_use][pi]
                else:
                    Ft_tr_v, Ft_va_v = _build_joint_feats(t_v)
                    d2_tr_v = np.sum((Ft_tr_v[:, None, :] - Ft_tr_v[None, :, :]) ** 2, axis=2)
                    pos_v = d2_tr_v[d2_tr_v > 0]
                    bw_v = max(float(np.median(pos_v)) if len(pos_v) > 0 else 1.0, 1.0)
                    k_row = np.exp(-0.5 * np.sum((Ft_va_v[pi : pi + 1] - Ft_tr_v) ** 2, axis=1) / bw_v)
                d_loc_v = unc_tr & (T_tr > t_v)
                if int(d_loc_v.sum()) < 3:
                    ui = np.where(unc_tr)[0]
                    if len(ui) > 0:
                        top = ui[np.argsort(T_tr[ui])[-min(3, len(ui)):]]
                        d_loc_v = np.zeros(len(tr_idx), dtype=bool)
                        d_loc_v[top] = True
                    else:
                        d_loc_v = np.ones(len(tr_idx), dtype=bool)
                w_v = k_row[d_loc_v] * g_tr_w[d_loc_v]
                ws_v = float(np.sum(w_v))
                if ws_v < 1e-12:
                    w_v = g_tr_w[d_loc_v]
                    ws_v = max(float(np.sum(w_v)), 1e-12)
                val_T_weights.append(w_v / ws_v)
                val_T_donors_orig.append(tr_idx[d_loc_v])

        folds.append({
            "val_idx": val_idx, "tr_idx": tr_idx, "c_times": c_times,
            "G_r_va": G_r_va, "weights_per_j": weights_per_j, "donors_orig_per_j": donors_orig_per_j,
            "val_T_weights": val_T_weights, "val_T_donors_orig": val_T_donors_orig,
            "fallback_donors_orig": tr_idx[unc_tr] if np.any(unc_tr) else tr_idx,
            "has_unc_tr": bool(np.any(unc_tr)),
        })

    return {
        "K": K, "T": T, "D": D, "has_censoring": True, "unit_rows": unit_rows,
        "folds": folds, "oof_g_at_T": oof_g_at_T, "censoring_model": censoring_model,
        "fold_ids": fold_ids, "positivity_clip_frac": float(n_pos_clipped) / max(K, 1),
        "strict_theory": bool(strict_theory),
    }


def _validate_strict_theory_args(
    strict_theory: bool,
    fixed_grid: Optional[np.ndarray],
    fixed_tau: Optional[float],
    allow_unbounded_tau: bool,
    _ctx: Optional[Dict] = None,
    has_grid_cache: bool = False,
    grid_name: str = "fixed_grid",
) -> None:
    if _ctx is not None and "strict_theory" in _ctx and bool(_ctx["strict_theory"]) != bool(strict_theory):
        raise ValueError(
            f"Cached _ctx has strict_theory={_ctx['strict_theory']!r}, incompatible with strict_theory={strict_theory!r}."
        )
    if fixed_grid is not None:
        g_arr = np.asarray(fixed_grid, dtype=np.float64)
        if g_arr.ndim != 1 or g_arr.size == 0:
            raise ValueError(f"{grid_name} must be a non-empty 1D array.")
        if not np.all(np.isfinite(g_arr)):
            raise ValueError(f"{grid_name} must contain only finite values (no NaN or +/-inf).")
        if g_arr.size > 1 and np.any(np.diff(g_arr) <= 0.0):
            raise ValueError(f"{grid_name} must be strictly increasing for valid quantile inversion.")
    if fixed_tau is not None:
        tv = float(fixed_tau)
        if not np.isfinite(tv) or tv <= 0.0:
            raise ValueError("fixed_tau must be a positive finite number whenever provided.")
    if strict_theory:
        if fixed_grid is None and not has_grid_cache:
            raise ValueError(f"strict_theory=True requires an explicit training-predetermined {grid_name}.")
        if not allow_unbounded_tau and fixed_tau is None:
            raise ValueError(
                "strict_theory=True requires a positive finite training-predetermined fixed_tau "
                "(or explicit allow_unbounded_tau=True)."
            )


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
    shrinkage_kappa: float = 12.0,
    n_folds: int = 5,
    n_grid: int = 240,
    tail_pi: bool = True,
    prefix_clip: bool = True,
    outcome_model: str = "rf_prox",
    unit_weights: Optional[np.ndarray] = None,
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    zero_augmentation: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
    _ctx: Optional[Dict] = None,
    _f_glob_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    """V-Fold Cross-Fitted Discrete Martingale AIPCW Conformal Quantile (DR-SurvUnit-CP).

    Supports two explicit execution modes:
      - `strict_theory=True`: Exact Theorem 3 / Corollary 1 mode with data-independent random V-folds,
        mandatory training-fixed grid `fixed_grid`, mandatory deterministic horizon `fixed_tau`
        (unless `allow_unbounded_tau=True` under full-support positivity), no heuristic prefix clipping
        or Tail-PI mixing (`prefix_clip` and `tail_pi` forced False), nominal conformal target `1 - alpha_tail`,
        and exact conformal empty-set rule `inf(emptyset) = +inf` (recording fallback/positivity diagnostics).
      - `strict_theory=False` (default practical mode): `(D, T)`-stratified folds, calibration-range
        grid, predictable observed-prefix constraint `prefix_clip`, optional partial-identification envelope `tail_pi`,
        finite-sample level `(1-alpha_tail)*(K+1)/K`, and finite grid endpoint fallback `grid[Q-1]`.
    """
    _validate_strict_theory_args(
        strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau,
        _ctx=_ctx, has_grid_cache=(_f_glob_cache is not None),
    )
    ctx = _ctx if _ctx is not None else _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    K, T, D, unit_rows = ctx["K"], ctx["T"], ctx["D"], ctx["unit_rows"]
    tau_eff = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    use_tail_pi = False if strict_theory else bool(tail_pi)
    use_prefix_clip = False if strict_theory else bool(prefix_clip)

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
    elif fixed_grid is not None:
        grid = np.asarray(fixed_grid, dtype=np.float64)
        Q = len(grid)
        f_glob = None
    else:
        glob_sc, _ = _extract_scores(None)
        if len(glob_sc) == 0:
            return float("inf") if strict_theory else 0.0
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

    stage_floor_hits = [0]

    def _compute_dr_cdf(sc_dict: Dict[str, np.ndarray], A_ind: np.ndarray, st_f: Optional[int]) -> np.ndarray:
        is_stage = st_f is not None
        U_obs = np.zeros((K, Q), dtype=np.float64)
        A_tau = A_ind.copy()
        for k, cu in enumerate(cal_cens):
            if tau_eff is not None and float(T[k]) > tau_eff:
                U_obs[k] = 0.0
                A_tau[k] = 0.0
            elif cu.event == 1 and cu.base.unit_id in sc_dict:
                U_obs[k] = (sc_dict[cu.base.unit_id][:, None] <= grid[None, :]).mean(axis=0)
        if not ctx["has_censoring"]:
            if unit_weights is not None:
                w_u = np.asarray(unit_weights, dtype=np.float64)
                w_norm = w_u / max(float(np.sum(w_u)), 1e-12)
                if is_stage:
                    raw_den = float(np.sum(w_norm * A_tau))
                    if raw_den < 0.05:
                        stage_floor_hits[0] += 1
                    return np.clip(
                        np.sum(w_norm[:, None] * U_obs, axis=0) / max(raw_den, 0.05),
                        0.0, 1.0,
                    )
                return np.sum(w_norm[:, None] * U_obs, axis=0)
            if is_stage:
                raw_den = float(A_tau.mean())
                if raw_den < 0.05:
                    stage_floor_hits[0] += 1
                return np.clip(U_obs.mean(axis=0) / max(raw_den, 0.05), 0.0, 1.0)
            return U_obs.mean(axis=0)

        psi_num = np.zeros((K, Q), dtype=np.float64)
        psi_den = np.ones((K, 1), dtype=np.float64)

        for fd in ctx["folds"]:
            val_idx = fd["val_idx"]
            c_times = fd["c_times"]
            G_r_va = fd["G_r_va"]
            M = len(c_times)
            T_va, D_va = T[val_idx], D[val_idx]
            fb_donors = fd.get("fallback_donors_orig", fd["tr_idx"])
            m_early_u = (
                np.broadcast_to(U_obs[fb_donors].mean(axis=0, keepdims=True), (len(val_idx), Q)).copy()
                if len(fb_donors) > 0 else np.zeros((len(val_idx), Q), dtype=np.float64)
            )
            m_early_a = (
                np.broadcast_to(A_tau[fb_donors, None].mean(axis=0, keepdims=True), (len(val_idx), 1)).copy()
                if len(fb_donors) > 0 else np.ones((len(val_idx), 1), dtype=np.float64)
            )
            if M == 0:
                if zero_augmentation:
                    m_eu_eff = np.zeros((len(val_idx), Q), dtype=np.float64)
                    m_ea_eff = np.zeros((len(val_idx), 1), dtype=np.float64)
                else:
                    m_eu_eff = m_early_u.copy()
                    if score_kind == "hi2" and use_prefix_clip:
                        for pi, k_orig in enumerate(val_idx):
                            t_v = float(T_va[pi])
                            cyc, yp, _, qh, st_k = unit_rows[int(k_orig)]
                            obs_m = (cyc <= t_v) & (st_k == st_f) if is_stage else (cyc <= t_v)
                            if np.any(obs_m):
                                y_min = np.maximum(t_v - cyc[obs_m], 0.0)
                                if rul_cap is not None:
                                    y_min = np.minimum(y_min, float(rul_cap))
                                det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                                obs_all = cyc <= t_v
                                y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                                omega = min(1.0, t_v / (t_v + max(y_now, 1.0)))
                                m_eu_eff[pi] = omega * np.minimum(m_eu_eff[pi], det_pref) + (1.0 - omega) * m_eu_eff[pi]
                    m_ea_eff = m_early_a.copy()
                psi_num[val_idx] = martingale_aipcw_unit_values(
                    T_va, D_va, U_obs[val_idx], np.zeros((len(val_idx), 0, Q)), c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_eu_eff, fixed_tau=tau_eff, m_at_T=m_eu_eff,
                )
                if is_stage:
                    psi_den[val_idx] = martingale_aipcw_unit_values(
                        T_va, D_va, A_tau[val_idx, None], np.zeros((len(val_idx), 0, 1)), c_times, G_r_va,
                        eta=eta, m_at_early_cens=m_ea_eff, fixed_tau=tau_eff, m_at_T=m_ea_eff,
                    )
                continue

            n_va = len(val_idx)
            m_num = np.zeros((n_va, M, Q), dtype=np.float64)
            m_den = np.zeros((n_va, M, 1), dtype=np.float64) if zero_augmentation else np.ones((n_va, M, 1), dtype=np.float64)
            m_T_u = np.zeros((n_va, Q), dtype=np.float64)
            m_T_a = np.zeros((n_va, 1), dtype=np.float64) if zero_augmentation else np.ones((n_va, 1), dtype=np.float64)

            if not zero_augmentation:
                for j, t_j in enumerate(c_times):
                    donors_orig = fd["donors_orig_per_j"][j]
                    pred_u = fd["weights_per_j"][j] @ U_obs[donors_orig]
                    if score_kind == "hi2" and use_prefix_clip:
                        for pi, k_orig in enumerate(val_idx):
                            if T_va[pi] >= t_j:
                                cyc, yp, _, qh, st_k = unit_rows[int(k_orig)]
                                obs_m = (cyc <= t_j) & (st_k == st_f) if is_stage else (cyc <= t_j)
                                if np.any(obs_m):
                                    y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                                    if rul_cap is not None:
                                        y_min = np.minimum(y_min, float(rul_cap))
                                    det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                                    obs_all = cyc <= t_j
                                    y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                                    omega = min(1.0, float(t_j) / (float(t_j) + max(y_now, 1.0)))
                                    pred_u[pi] = omega * np.minimum(pred_u[pi], det_pref) + (1.0 - omega) * pred_u[pi]
                    m_num[:, j, :] = pred_u
                    if is_stage:
                        pred_a = fd["weights_per_j"][j] @ A_tau[donors_orig, None]
                        if tau_eff is None:
                            reached = np.array(
                                [np.any((unit_rows[int(k_orig)][0] <= t_j) & (unit_rows[int(k_orig)][4] == st_f)) for k_orig in val_idx],
                                dtype=bool,
                            )
                            pred_a[reached, 0] = 1.0
                        m_den[:, j, :] = pred_a

                val_tw = fd.get("val_T_weights")
                val_td = fd.get("val_T_donors_orig")
                for pi, k_orig in enumerate(val_idx):
                    t_v = float(T_va[pi])
                    if val_tw is not None and val_td is not None:
                        pu_v = val_tw[pi] @ U_obs[val_td[pi]]
                    else:
                        pu_v = m_early_u[pi].copy()
                    if score_kind == "hi2" and use_prefix_clip:
                        cyc, yp, _, qh, st_k = unit_rows[int(k_orig)]
                        obs_m = (cyc <= t_v) & (st_k == st_f) if is_stage else (cyc <= t_v)
                        if np.any(obs_m):
                            y_min = np.maximum(t_v - cyc[obs_m], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                            obs_all = cyc <= t_v
                            y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                            omega = min(1.0, t_v / (t_v + max(y_now, 1.0)))
                            pu_v = omega * np.minimum(pu_v, det_pref) + (1.0 - omega) * pu_v
                    m_T_u[pi] = pu_v
                    if is_stage:
                        if val_tw is not None and val_td is not None:
                            pa_v = float((val_tw[pi] @ A_tau[val_td[pi], None])[0])
                        else:
                            pa_v = float(m_early_a[pi, 0])
                        if tau_eff is None:
                            cyc, _, _, _, st_k = unit_rows[int(k_orig)]
                            if np.any((cyc <= t_v) & (st_k == st_f)):
                                pa_v = 1.0
                        m_T_a[pi, 0] = pa_v

            psi_num[val_idx] = martingale_aipcw_unit_values(
                T_va, D_va, U_obs[val_idx], m_num, c_times, G_r_va,
                eta=eta, m_at_early_cens=m_T_u, fixed_tau=tau_eff, m_at_T=m_T_u,
            )
            if is_stage:
                psi_den[val_idx] = martingale_aipcw_unit_values(
                    T_va, D_va, A_tau[val_idx, None], m_den, c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_T_a, fixed_tau=tau_eff, m_at_T=m_T_a,
                )

        if unit_weights is not None:
            w_u = np.asarray(unit_weights, dtype=np.float64)
            w_norm = w_u / max(float(np.sum(w_u)), 1e-12)
            num = np.sum(w_norm[:, None] * psi_num, axis=0)
            if is_stage:
                raw_den = float(np.sum(w_norm * psi_den[:, 0]))
                if raw_den < 0.05:
                    stage_floor_hits[0] += 1
                f_raw = num / max(raw_den, 0.05)
            else:
                f_raw = num
        else:
            num = np.mean(psi_num, axis=0)
            if is_stage:
                raw_den = float(np.mean(psi_den))
                if raw_den < 0.05:
                    stage_floor_hits[0] += 1
                f_raw = num / max(raw_den, 0.05)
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
            gamma = (ku_st - 4.0) / (ku_st - 4.0 + max(float(shrinkage_kappa), 1e-6)) if shrinkage_kappa > 0 else 1.0
            f_use = gamma * f_st + (1.0 - gamma) * f_glob
        else:
            f_use = f_glob
    else:
        f_use = f_glob

    if use_tail_pi and score_kind == "hi2" and ctx["has_censoring"]:
        tau_cal, p_cal_tail = estimate_calibration_tail_prob(cal_cens, eta=eta)
        oof_g = ctx.get("oof_g_at_T", np.ones(K, dtype=np.float64))
        w_norm_pi = (
            np.asarray(unit_weights, dtype=np.float64) / max(float(np.sum(unit_weights)), 1e-12)
            if unit_weights is not None
            else np.full(K, 1.0 / max(K, 1), dtype=np.float64)
        )
        if ctx.get("censoring_model", "km") != "km":
            boundary = (D == 0) & ((oof_g <= float(eta) + 1e-6) | (T >= tau_cal - 1e-9))
            b_unw = float(np.mean(boundary))
            b_mass = float(np.sum(w_norm_pi[boundary]))
            p_scaled = p_cal_tail * (b_mass / b_unw) if (unit_weights is not None and b_unw > 0.0) else p_cal_tail
            p_eff = min(max(p_scaled, b_mass), 0.50)
        else:
            boundary = (D == 0) & (T >= tau_cal - 1e-9)
            b_unw = float(np.mean(boundary))
            b_mass = float(np.sum(w_norm_pi[boundary]))
            p_eff = min(p_cal_tail * (b_mass / b_unw), 0.50) if (unit_weights is not None and b_unw > 0.0) else p_cal_tail
        if p_eff > 1e-6 and np.any(boundary):
            tail_cdfs = []
            tail_ws = []
            for k in np.where(boundary)[0]:
                cyc, _, _, qh, _ = unit_rows[int(k)]
                if len(cyc) > 0:
                    y_min = np.maximum(T[int(k)] - cyc, 0.0)
                    if rul_cap is not None:
                        y_min = np.minimum(y_min, float(rul_cap))
                    tail_cdfs.append(((y_min - qh)[:, None] <= grid[None, :]).mean(axis=0))
                    tail_ws.append(float(unit_weights[int(k)]) if unit_weights is not None else 1.0)
            if len(tail_cdfs) > 0:
                w_arr = np.asarray(tail_ws, dtype=np.float64)
                w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                f_det_tail = np.sum(w_arr[:, None] * np.asarray(tail_cdfs, dtype=np.float64), axis=0)
                f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(
                    np.arange(Q), (1.0 - p_eff) * f_use + p_eff * f_det_tail
                )

    if strict_theory:
        target = 1.0 - float(alpha_tail)
    elif unit_weights is not None:
        w_u = np.asarray(unit_weights, dtype=np.float64)
        k_eff = float((np.sum(w_u) ** 2) / max(float(np.sum(w_u ** 2)), 1e-12))
        target = min((1.0 - alpha_tail) * (k_eff + 1.0) / max(k_eff, 1.0), 0.995)
    else:
        target = min((1.0 - alpha_tail) * (K + 1.0) / K, 0.995)
    idx = int(np.searchsorted(f_use, target, side="left"))
    is_empty = idx >= Q
    if diagnostics_out is not None:
        diagnostics_out[f"{score_kind}_{'glob' if stage_filter is None else stage_filter}"] = {
            "empty_set_fallback": bool(is_empty),
            "max_cdf": float(f_use[-1]) if Q > 0 else 0.0,
            "target": float(target),
            "positivity_clip_frac": float(ctx.get("positivity_clip_frac", 0.0)),
            "stage_den_floor_hits": int(stage_floor_hits[0]),
        }
    if is_empty and strict_theory:
        return float("inf")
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
    shrinkage_kappa: float = 12.0,
    n_folds: int = 5,
    tail_pi: bool = True,
    prefix_clip: bool = True,
    outcome_model: str = "rf_prox",
    unit_weights: Optional[np.ndarray] = None,
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    zero_augmentation: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
    _ctx: Optional[Dict] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]:
    """Full DR-SurvUnit-CP calibrator returning stage maps (supports both strict_theory and practical modes)."""
    _validate_strict_theory_args(strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau)
    ctx = _ctx if _ctx is not None else _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    common_kw = dict(
        eta=eta, censoring_model=censoring_model, rul_cap=rul_cap, shrinkage_kappa=shrinkage_kappa,
        n_folds=n_folds, tail_pi=tail_pi, prefix_clip=prefix_clip, outcome_model=outcome_model,
        unit_weights=unit_weights, strict_theory=strict_theory, fixed_grid=fixed_grid,
        fixed_tau=fixed_tau, allow_unbounded_tau=allow_unbounded_tau,
        zero_augmentation=zero_augmentation, fold_seed=fold_seed, diagnostics_out=diagnostics_out, _ctx=ctx,
    )
    q_lo_glob = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "lo2", alpha / 2.0, two_sided=True, **common_kw)
    q_hi_glob = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "hi2", alpha / 2.0, two_sided=True, **common_kw)
    q_1s_glob = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "lo1", alpha, two_sided=False, **common_kw)
    if not stage_adaptive:
        return {-1: q_lo_glob}, {-1: q_hi_glob}, {-1: q_1s_glob}

    q_lo_map, q_hi_map, q_1s_map = {-1: q_lo_glob}, {-1: q_hi_glob}, {-1: q_1s_glob}
    for g in np.unique(cal_stages_all):
        gi = int(g)
        st_kw = dict(
            stage_filter=gi, cal_stages_unc=cal_stages_unc, cal_stages_all=cal_stages_all,
            min_unc_units=min_unc_units, **common_kw,
        )
        q_lo_map[gi] = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "lo2", alpha / 2.0, two_sided=True, **st_kw)
        q_hi_map[gi] = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "hi2", alpha / 2.0, two_sided=True, **st_kw)
        q_1s_map[gi] = calibrate_dr_survunit_tail(cal_cens, cb_unc, cb_all, "lo1", alpha, two_sided=False, **st_kw)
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
    cost_rate_100: float = 0.0
    mean_useful_cycles: float = 0.0
    actual_cycle1_rate: float = 0.0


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


def compute_severity_shortfall_loss(
    true_ruls: np.ndarray,
    lower_bounds: np.ndarray,
    threshold_lambda: float,
    lead_time: float = 10.0,
) -> float:
    """Continuous bounded monotone lead-time shortfall severity loss in [0, 1] (Theorem 5).

    - 0.0 if preventive replacement triggers with at least `lead_time` cycles remaining;
    - (lead_time - rem) / lead_time in (0, 1] if triggered inside the unsafe lead-time window;
    - 1.0 if never triggered prior to catastrophic run-to-failure.
    Strictly non-increasing in threshold_lambda and satisfies exact F_{k,u^-}-predictable partial
    observability: tau_k(lambda) <= u - lead_time implies loss == 0 deterministically.
    """
    trig = np.where(lower_bounds <= threshold_lambda)[0]
    if len(trig) == 0:
        return 1.0
    rem = float(true_ruls[int(trig[0])])
    if rem >= lead_time:
        return 0.0
    return float(np.clip((lead_time - rem) / max(float(lead_time), 1e-6), 0.0, 1.0))


def calibrate_survunit_crc(
    cal_units_true_ruls: List[np.ndarray],
    cal_units_lower_bounds: List[np.ndarray],
    cal_unit_weights: np.ndarray,
    alpha_risk: float,
    lead_time: float = 10.0,
    w_test: Optional[float] = None,
    enforce_lead_floor: bool = True,
    n_grid: int = 250,
    loss_mode: str = "binary",
) -> float:
    if loss_mode not in {"binary", "severity"}:
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}")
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
        if loss_mode == "severity":
            losses = np.array([
                compute_severity_shortfall_loss(r, lb, float(lam), lead_time=lead_time)
                for r, lb in zip(cal_units_true_ruls, cal_units_lower_bounds)
            ], dtype=np.float64)
        else:
            losses = np.array([
                1.0 if simulate_unit_maintenance(r, lb, float(lam), lead_time=lead_time)[0] else 0.0
                for r, lb in zip(cal_units_true_ruls, cal_units_lower_bounds)
            ], dtype=np.float64)
        if (float(np.dot(w, losses)) + wt) / denom <= alpha_risk:
            return float(lam)
    return float("inf")


def calibrate_worstcase_po_crc(
    cal_cens: List[CensoredUnitRecord],
    cal_ruls_by_uid: Dict[str, np.ndarray],
    cal_lbs_by_uid: Dict[str, np.ndarray],
    alpha_risk: float,
    lead_time: float = 10.0,
    n_grid: int = 180,
    loss_mode: str = "binary",
    fixed_lambda_grid: Optional[np.ndarray] = None,
) -> float:
    """Exact Finite-Sample Partial-Observability Conformal Risk Control under Exchangeable Units (WC-PO-CRC).

    Constructs the pathwise deterministic upper loss envelope l_bar^{WC}_k(lambda) >= l_k(lambda)
    across all K exchangeable calibration units without any censoring/nuisance model:
      - Uncensored (event == 1): exact observed loss l_k(lambda) in [0, 1].
      - Censored (event == 0) at T_k:
          * binary mode: 0.0 if tau_k(lambda) <= T_k - lead_time, else 1.0.
          * severity mode: clip(1 - (T_k - tau_k(lambda)) / lead_time, 0, 1) if tau_k(lambda) <= T_k, else 1.0.
    Because tau_k(lambda) is piecewise-constant right-continuous and only jumps downward at observed
    q_lo_1s values, evaluating the sorted unique jump candidates in [lead_time, +inf) (when fixed_lambda_grid
    is None) computes the EXACT continuous half-line infimum over [lead_time, +inf) with zero grid error,
    guaranteeing exact finite-sample marginal risk E[l_{K+1}(lambda_hat) I(E_{K+1} - 1 >= lead_time)] <= alpha_risk
    and unconditional risk E[l_{K+1}(lambda_hat)] <= alpha_risk + E[l_{K+1}(+inf)].
    """
    if loss_mode not in {"binary", "severity"}:
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}")
    K = len(cal_cens)
    if K == 0 or (1.0 / (float(K) + 1.0)) > alpha_risk:
        return float("inf")
    lbs_list = [np.asarray(cal_lbs_by_uid[cu.base.unit_id], dtype=np.float64) for cu in cal_cens]
    if fixed_lambda_grid is not None:
        g_arr = np.asarray(fixed_lambda_grid, dtype=np.float64)
        if g_arr.ndim != 1 or g_arr.size == 0 or not np.all(np.isfinite(g_arr)):
            raise ValueError("fixed_lambda_grid must be a non-empty 1D array of finite numbers.")
        if np.any(g_arr < float(lead_time) - 1e-12):
            raise ValueError("fixed_lambda_grid entries must satisfy lambda >= lead_time (Theorem 5).")
        grid = np.unique(g_arr)
    else:
        all_lbs = np.concatenate([lb for lb in lbs_list if len(lb) > 0])
        jumps = all_lbs[np.isfinite(all_lbs) & (all_lbs > float(lead_time))]
        grid = np.unique(np.concatenate([np.array([float(lead_time)], dtype=np.float64), jumps]))
    if len(grid) == 0:
        return float("inf")

    def _wc_feasible(lam: float) -> bool:
        wc_losses = np.ones(K, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            uid = cu.base.unit_id
            lb = cal_lbs_by_uid[uid]
            if cu.event == 1:
                if loss_mode == "severity":
                    wc_losses[k] = compute_severity_shortfall_loss(cal_ruls_by_uid[uid], lb, lam, lead_time=lead_time)
                else:
                    wc_losses[k] = 1.0 if simulate_unit_maintenance(cal_ruls_by_uid[uid], lb, lam, lead_time=lead_time)[0] else 0.0
            else:
                t_obs = float(cu.observed_duration)
                trig = np.where(lb <= lam)[0]
                if len(trig) > 0:
                    tau_k = float(trig[0] + 1)
                    if tau_k <= t_obs - float(lead_time):
                        wc_losses[k] = 0.0
                    elif loss_mode == "severity" and tau_k <= t_obs:
                        wc_losses[k] = float(np.clip(1.0 - (t_obs - tau_k) / max(float(lead_time), 1e-6), 0.0, 1.0))
        return (float(np.sum(wc_losses)) + 1.0) / (float(K) + 1.0) <= alpha_risk

    if not _wc_feasible(float(grid[-1])):
        return float("inf")
    lo_i, hi_i = 0, len(grid) - 1
    while lo_i < hi_i:
        mid_i = (lo_i + hi_i) // 2
        if _wc_feasible(float(grid[mid_i])):
            hi_i = mid_i
        else:
            lo_i = mid_i + 1
    return float(grid[lo_i])


def calibrate_dr_survunit_crc(
    cal_cens: List[CensoredUnitRecord],
    cal_ruls_by_uid: Dict[str, np.ndarray],
    cal_lbs_by_uid: Dict[str, np.ndarray],
    alpha_risk: float,
    lead_time: float = 10.0,
    eta: float = 0.10,
    censoring_model: str = "km",
    n_folds: int = 5,
    n_grid: int = 180,
    gamma_mnar: float = 1.0,
    loss_mode: str = "binary",
    strict_theory: bool = False,
    fixed_lambda_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    fold_seed: int = 42,
    mnar_bound_mode: str = "dr_centered",
    diagnostics_out: Optional[Dict] = None,
) -> float:
    """Theorem 5b & MNAR Extension: V-Fold Cross-Fitted Partial-Observability DR-SurvUnit-CRC.

    - Returns `float("inf")` when the feasible threshold set is empty, guaranteeing immediate
      cycle-1 preventive replacement tau_{K+1}(+inf) = 1 regardless of fresh-asset prediction scale.
    - Handles `M == 0` out-of-fold censoring edge case with predictable partial-observability zeroing.
    - When `strict_theory=True`, enforces explicit training-fixed `fixed_lambda_grid` and `fixed_tau`
      (or `allow_unbounded_tau=True`) alongside data-independent random V-folds.
    """
    if censoring_model not in {"km", "cox", "dyn_cox"}:
        raise ValueError(f"Unknown censoring_model for DR-SurvUnit-CRC: {censoring_model!r}")
    if loss_mode not in {"binary", "severity"}:
        raise ValueError(f"Unknown loss_mode for DR-SurvUnit-CRC: {loss_mode!r}")
    _validate_strict_theory_args(
        strict_theory, fixed_lambda_grid, fixed_tau, allow_unbounded_tau, grid_name="fixed_lambda_grid"
    )
    if fixed_lambda_grid is not None:
        g_lam = np.asarray(fixed_lambda_grid, dtype=np.float64)
        if np.any(g_lam < float(lead_time) - 1e-12):
            raise ValueError("fixed_lambda_grid entries must satisfy lambda >= lead_time (Theorem 5).")
    tau_eff = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    gamma_val = max(float(gamma_mnar), 1.0)
    sinh_g = float(np.sinh(np.log(gamma_val))) if gamma_val > 1.0 else 0.0
    K = len(cal_cens)
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])

    lbs_list = [cal_lbs_by_uid[cu.base.unit_id] for cu in cal_cens]
    dyn_seqs_all = []
    cyc_seqs_all = []
    for cu, lb in zip(cal_cens, lbs_list):
        u_cyc = cu.truncated_record.cycles
        u_hi = cu.truncated_record.hi
        if len(u_cyc) == len(lb) and len(u_cyc) > 0:
            cyc_k = u_cyc
        elif len(u_cyc) > len(lb) and len(lb) > 0:
            cyc_k = u_cyc[-len(lb) :]
        else:
            cyc_k = np.arange(1.0, len(lb) + 1.0, dtype=np.float64)
        if len(u_hi) > 0 and len(u_cyc) > 0:
            idx_hi = np.clip(np.searchsorted(u_cyc, cyc_k), 0, len(u_hi) - 1)
            hi_seq = u_hi[idx_hi]
        else:
            hi_seq = np.zeros(len(lb), dtype=np.float64)
        dyn_seqs_all.append(np.column_stack([hi_seq, lb]))
        cyc_seqs_all.append(cyc_k)

    if fixed_lambda_grid is not None:
        grid = np.asarray(fixed_lambda_grid, dtype=np.float64)
    else:
        max_lb = max(float(np.max(lb)) for lb in lbs_list)
        grid = np.linspace(lead_time, max(lead_time + 10.0, max_lb + 5.0), n_grid)

    has_censoring = int(np.sum(D == 0)) > 0
    if has_censoring:
        fold_ids = (
            _make_random_folds(K, n_folds=n_folds, seed=fold_seed)
            if strict_theory
            else _make_stratified_folds(T, D, n_folds=n_folds)
        )
        V = int(np.max(fold_ids)) + 1
    else:
        fold_ids = np.zeros(K, dtype=np.int64)
        V = 1

    fold_ctx = []
    min_fold_size = K
    if has_censoring:
        for v in range(V):
            val_idx = np.where(fold_ids == v)[0]
            tr_idx = np.where(fold_ids != v)[0]
            if len(val_idx) == 0 or len(tr_idx) == 0:
                continue
            min_fold_size = min(min_fold_size, len(val_idx))
            T_tr, D_tr, Z_tr = T[tr_idx], D[tr_idx], Z[tr_idx]
            T_va, D_va, Z_va = T[val_idx], D[val_idx], Z[val_idx]
            sc = StandardScaler().fit(Z_tr)
            Zs_tr = np.clip(sc.transform(Z_tr), -4.0, 4.0)
            Zs_va = np.clip(sc.transform(Z_va), -4.0, 4.0)
            d2_tr = np.sum((Zs_tr[:, None, :] - Zs_tr[None, :, :]) ** 2, axis=2)
            pos_d2 = d2_tr[d2_tr > 0]
            bw = max(float(np.median(pos_d2)) if len(pos_d2) > 0 else 1.0, 1.0)
            K_vt = np.exp(-0.5 * np.sum((Zs_va[:, None, :] - Zs_tr[None, :, :]) ** 2, axis=2) / bw)

            if censoring_model == "dyn_cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
                cyc_tr = [cyc_seqs_all[int(i)] for i in tr_idx]
                cyc_va = [cyc_seqs_all[int(i)] for i in val_idx]
                dcox = DynamicCoxCensoringModel(l2_reg=4.0, max_z_pcs=1).fit(
                    T_tr, D_tr, [dyn_seqs_all[int(i)] for i in tr_idx], Z_tr, cyc_seqs=cyc_tr
                )
                c_times, G_r_tr = dcox.censoring_table([dyn_seqs_all[int(i)] for i in tr_idx], Z_tr, cyc_seqs=cyc_tr)
                _, G_r_va = dcox.censoring_table([dyn_seqs_all[int(i)] for i in val_idx], Z_va, cyc_seqs=cyc_va)
            elif censoring_model == "cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
                cox = CoxCensoringModel(l2_reg=2.0, max_components=3).fit(T_tr, D_tr, Z_tr)
                c_times, G_r_tr = cox.censoring_table(Z_tr)
                _, G_r_va = cox.censoring_table(Z_va)
            else:
                c_times, G_r_tr = km_censoring_table(T_tr, D_tr)
                G_r_va = (
                    np.broadcast_to(G_r_tr[0:1, :], (len(val_idx), len(c_times))).copy()
                    if len(c_times) > 0
                    else np.ones((len(val_idx), 0), dtype=np.float64)
                )
            g_tr_w = np.ones(len(tr_idx), dtype=np.float64)
            if len(c_times) > 0:
                G_safe = np.maximum(G_r_tr, float(eta))
                for pi in range(len(tr_idx)):
                    je = int(np.searchsorted(c_times, T_tr[pi], side="left"))
                    g_tr_w[pi] = 1.0 / (float(G_safe[pi, je - 1]) if je > 0 else 1.0)
            fold_ctx.append((val_idx, tr_idx, T_tr, D_tr, T_va, D_va, c_times, G_r_va, K_vt, g_tr_w))

    r_raw = np.zeros(len(grid), dtype=np.float64)

    for gi, lam in enumerate(grid):
        L_obs = np.zeros((K, 1), dtype=np.float64)
        trig_cycles = np.full(K, np.inf, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            uid = cu.base.unit_id
            lb = cal_lbs_by_uid[uid]
            trig = np.where(lb <= lam)[0]
            if len(trig) > 0:
                trig_cycles[k] = float(trig[0] + 1)
            if cu.event == 1 and (tau_eff is None or cu.observed_duration <= tau_eff):
                if loss_mode == "severity":
                    L_obs[k, 0] = compute_severity_shortfall_loss(cal_ruls_by_uid[uid], lb, float(lam), lead_time=lead_time)
                else:
                    L_obs[k, 0] = 1.0 if simulate_unit_maintenance(cal_ruls_by_uid[uid], lb, float(lam), lead_time=lead_time)[0] else 0.0

        if not has_censoring:
            r_raw[gi] = float(L_obs.mean())
        else:
            psi_all = np.zeros((K, 1), dtype=np.float64)
            for val_idx, tr_idx, T_tr, D_tr, T_va, D_va, c_times, G_r_va, K_vt, g_tr_w in fold_ctx:
                M = len(c_times)
                # Keep all uncensored survivors (E_i > u) in the donor pool; L_obs already zeroes out E_i > tau_eff
                # so m_hat targets E[l(lambda) I(E <= tau_eff) | F_{u-}, E > u] consistently with Theorem 5(b).
                unc_tr = (D_tr == 1)
                tr_trig = trig_cycles[tr_idx]
                va_trig = trig_cycles[val_idx]
                if M == 0:
                    fb = tr_idx[unc_tr] if np.any(unc_tr) else tr_idx
                    m_early_m0 = np.full((len(val_idx), 1), float(L_obs[fb].mean()) if len(fb) > 0 else 0.0, dtype=np.float64)
                    m_early_m0[va_trig <= (T_va - lead_time), 0] = 0.0
                    psi_all[val_idx] = martingale_aipcw_unit_values(
                        T_va, D_va, L_obs[val_idx], np.zeros((len(val_idx), 0, 1)), c_times, G_r_va,
                        eta=eta, m_at_early_cens=m_early_m0, fixed_tau=tau_eff,
                    )
                    continue
                m_va = np.zeros((len(val_idx), M, 1), dtype=np.float64)
                m_early = np.zeros((len(val_idx), 1), dtype=np.float64)
                for j, t_j in enumerate(c_times):
                    donors = unc_tr & (T_tr > t_j) & (tr_trig > t_j - lead_time)
                    if int(donors.sum()) < 2:
                        donors = unc_tr & (T_tr > t_j)
                    if int(donors.sum()) < 2:
                        donors = unc_tr
                    if not np.any(donors):
                        continue
                    Wj = K_vt[:, donors] * g_tr_w[None, donors]
                    Ws = Wj.sum(axis=1, keepdims=True)
                    zr = Ws[:, 0] < 1e-12
                    if np.any(zr):
                        Wj[zr] = g_tr_w[None, donors]
                        Ws = Wj.sum(axis=1, keepdims=True)
                    pred_raw = (Wj @ L_obs[tr_idx[donors]]) / Ws
                    if j == 0:
                        m_early = pred_raw.copy()
                        m_early[va_trig <= (T_va - lead_time), 0] = 0.0
                    pred_j = pred_raw.copy()
                    pred_j[va_trig <= (t_j - lead_time), 0] = 0.0
                    m_va[:, j, :] = pred_j
                m_T_va = np.zeros((len(val_idx), 1), dtype=np.float64)
                for pi in range(len(val_idx)):
                    t_v = float(T_va[pi])
                    if va_trig[pi] <= (t_v - lead_time):
                        m_T_va[pi, 0] = 0.0
                        continue
                    d_v = unc_tr & (T_tr > t_v) & (tr_trig > t_v - lead_time)
                    if int(d_v.sum()) < 2:
                        d_v = unc_tr & (T_tr > t_v)
                    if int(d_v.sum()) < 2:
                        d_v = unc_tr
                    if np.any(d_v):
                        wv = K_vt[pi, d_v] * g_tr_w[d_v]
                        wsv = float(np.sum(wv))
                        if wsv < 1e-12:
                            wv = g_tr_w[d_v]
                            wsv = max(float(np.sum(wv)), 1e-12)
                        m_T_va[pi, 0] = float(np.dot(wv / wsv, L_obs[tr_idx[d_v], 0]))
                psi_va = martingale_aipcw_unit_values(
                    T_va, D_va, L_obs[val_idx], m_va, c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_T_va, fixed_tau=tau_eff, m_at_T=m_T_va,
                )
                if gamma_val > 1.0 + 1e-12:
                    G_r_safe = np.maximum(G_r_va, float(eta))
                    G_l_safe = np.ones_like(G_r_safe)
                    if M > 1:
                        G_l_safe[:, 1:] = G_r_safe[:, :-1]
                    d_lam_eff = np.maximum(0.0, 1.0 - G_r_safe / np.maximum(G_l_safe, 1e-12))
                    Y_c = (T_va[:, None] > c_times[None, :]) | ((T_va[:, None] == c_times[None, :]) & (D_va[:, None] == 0))
                    if tau_eff is not None:
                        Y_c = Y_c & (c_times[None, :] <= tau_eff)
                    m_cl = np.clip(m_va[:, :, 0], 0.0, 1.0)
                    if mnar_bound_mode == "sharp_lp":
                        pen_va = np.minimum((gamma_val - 1.0) * m_cl, (1.0 - 1.0 / gamma_val) * (1.0 - m_cl))
                        pen_va[va_trig[:, None] <= (c_times[None, :] - lead_time)] = 0.0
                    elif mnar_bound_mode == "sharp_lp_hazard_cap":
                        rho_hi = np.minimum(gamma_val, 1.0 / np.maximum(d_lam_eff, 1e-12))
                        pen_va = np.minimum(np.maximum(rho_hi - 1.0, 0.0) * m_cl, (1.0 - 1.0 / gamma_val) * (1.0 - m_cl))
                        pen_va[va_trig[:, None] <= (c_times[None, :] - lead_time)] = 0.0
                    else:
                        pen_va = sinh_g * 2.0 * m_cl * (1.0 - m_cl)
                    b_va = np.sum(
                        Y_c.astype(np.float64) * (pen_va / G_r_safe) * d_lam_eff, axis=1, keepdims=True
                    )
                    psi_va = psi_va + b_va
                psi_all[val_idx] = psi_va
            r_raw[gi] = float(np.mean(psi_all))

    r_iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0).fit_transform(np.arange(len(grid)), r_raw)
    r_upper = (r_iso * float(K) + 1.0) / (float(K) + 1.0)
    feasible = np.where(r_upper <= alpha_risk)[0]
    hoeffding_conc_95_raw = float(
        (1.0 / max(float(eta), 1e-6)) * np.sqrt(2.0 * np.log(2.0 * max(V, 1) * len(grid) / 0.05) / max(min_fold_size, 1))
    )
    hoeffding_conc_95 = min(1.0, hoeffding_conc_95_raw)
    if diagnostics_out is not None:
        diagnostics_out["feasible_found"] = bool(len(feasible) > 0)
        diagnostics_out["min_r_upper"] = float(np.min(r_upper)) if len(r_upper) > 0 else 1.0
        diagnostics_out["cushion_floor"] = float(1.0 / (float(K) + 1.0))
        diagnostics_out["hoeffding_conc_95"] = hoeffding_conc_95
        diagnostics_out["hoeffding_conc_95_raw"] = hoeffding_conc_95_raw
    if len(feasible) > 0:
        return float(grid[int(feasible[0])])
    return float("inf")


def evaluate_maintenance_fleet(
    test_units_true_ruls: List[np.ndarray],
    test_units_lower_bounds: List[np.ndarray],
    threshold_lambda: float,
    cost_preventive: float = 1.0,
    cost_failure: float = 10.0,
    lead_time: float = 10.0,
    wasted_cycle_penalty: float = 0.5,
    downtime_preventive: float = 1.0,
    downtime_failure: float = 25.0,
) -> MaintenanceResult:
    """Evaluate closed-loop replacement under a unified continue-operating lead-time renewal protocol.

    Physical protocol:
      - Replacement order placed at cycle tau = trig[0] + 1; asset continues operating during lead_time.
      - Safe preventive replacement (E - tau >= lead_time): completes at U = tau + lead_time useful cycles,
        wasting W = E - (tau + lead_time) cycles (exact conservation U + W == E), incurring cost_preventive
        and downtime_preventive (calendar renewal cycle T_cyc = U + downtime_preventive).
      - Unplanned failure (never triggered or E - tau < lead_time): runs to failure U = E (W = 0, U + W == E),
        incurring cost_failure and downtime_failure (calendar renewal cycle T_cyc = E + downtime_failure).
      - Calendar Renewal-Reward Cost Rate: CR_100 = 100 * E[Cost] / E[T_cyc].
    """
    fails, costs, wastes, base_costs, useful_cycles, renewal_cycles, cyc1_trigs = [], [], [], [], [], [], []
    for r, lb in zip(test_units_true_ruls, test_units_lower_bounds):
        failed, wasted, base_c = simulate_unit_maintenance(
            r, lb, threshold_lambda, cost_preventive=cost_preventive,
            cost_failure=cost_failure, lead_time=lead_time,
        )
        trig = np.where(lb <= threshold_lambda)[0]
        cyc1_trigs.append(1.0 if (len(trig) > 0 and int(trig[0]) == 0) else 0.0)
        total_life = max(float(len(r)), 1.0)
        if failed or len(trig) == 0:
            useful = total_life
            dt = float(downtime_failure)
        else:
            useful = min(total_life, float(trig[0] + 1) + float(lead_time))
            dt = float(downtime_preventive)
        c = base_c + wasted_cycle_penalty * (wasted / total_life) * cost_preventive
        fails.append(1.0 if failed else 0.0)
        costs.append(c)
        base_costs.append(base_c)
        useful_cycles.append(useful)
        renewal_cycles.append(useful + dt)
        wastes.append(wasted)
    mean_useful = float(np.mean(useful_cycles))
    mean_renewal = float(np.mean(renewal_cycles))
    cost_rate_100 = 100.0 * float(np.mean(base_costs)) / max(mean_renewal, 1.0)
    return MaintenanceResult(
        lambda_hat=float(threshold_lambda),
        target_risk=float("nan"),
        failure_rate=float(np.mean(fails)),
        mean_cost=float(np.mean(costs)),
        mean_wasted_rul=float(np.mean(wastes)),
        n_units=len(test_units_true_ruls),
        cost_rate_100=cost_rate_100,
        mean_useful_cycles=mean_useful,
        actual_cycle1_rate=float(np.mean(cyc1_trigs)) if cyc1_trigs else 0.0,
    )


# ---------------------------------------------------------------------------
# 6. Strictly Proper Scoring Rules & Unit-Level Evaluation Metrics
# ---------------------------------------------------------------------------

def winkler_interval_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)
    finite_m = np.isfinite(hi)
    out = np.full_like(y, np.inf, dtype=np.float64)
    if np.any(finite_m):
        yf, lof, hif = y[finite_m], lo[finite_m], hi[finite_m]
        out[finite_m] = (hif - lof) + (2.0 / alpha) * np.maximum(lof - yf, 0.0) + (2.0 / alpha) * np.maximum(yf - hif, 0.0)
    return out


def pinball_loss_lower(y_true: np.ndarray, lower: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    return alpha * np.maximum(y - lo, 0.0) + (1.0 - alpha) * np.maximum(lo - y, 0.0)


def evaluate_intervals(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    unit_ids: np.ndarray, stages: Optional[np.ndarray] = None, alpha: float = 0.10,
    mean_life: Optional[float] = None,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)
    cov = ((y >= lo) & (y <= hi)).astype(np.float64)
    finite_cyc = np.isfinite(hi)
    width = np.where(finite_cyc, hi - lo, np.inf)
    winkler = winkler_interval_score(y, lo, hi, alpha=alpha)

    uniq = np.unique(unit_ids)
    u_cov = np.array([cov[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_fin = np.array([bool(np.all(finite_cyc[unit_ids == u])) for u in uniq], dtype=bool)
    u_width = np.array([width[unit_ids == u].mean() if np.all(finite_cyc[unit_ids == u]) else np.inf for u in uniq], dtype=np.float64)
    u_winkler = np.array([winkler[unit_ids == u].mean() if np.all(finite_cyc[unit_ids == u]) else np.inf for u in uniq], dtype=np.float64)
    scale_life = (
        float(mean_life)
        if (mean_life is not None and float(mean_life) > 0.0)
        else float(np.mean([np.sum(unit_ids == u) for u in uniq]))
    )
    fin_width_mean = float(u_width[u_fin].mean()) if np.any(u_fin) else float("nan")
    fin_winkler_mean = float(u_winkler[u_fin].mean()) if np.any(u_fin) else float("nan")

    res: Dict[str, float] = {
        "pooled_cov": float(cov.mean()),
        "unit_cov_mean": float(u_cov.mean()),
        "unit_cov_q10": float(np.quantile(u_cov, 0.10)),
        "unit_cov_std": float(u_cov.std(ddof=0)),
        "finite_rate": float(finite_cyc.mean()),
        "unit_finite_rate": float(u_fin.mean()),
        "unit_width_mean": float(u_width.mean()),
        "unit_winkler_mean": float(u_winkler.mean()),
        "unit_norm_winkler_mean": float(u_winkler.mean() / max(scale_life, 1.0)),
        "unit_finite_width_mean": fin_width_mean,
        "unit_finite_winkler_mean": fin_winkler_mean,
        "unit_finite_norm_winkler_mean": float(fin_winkler_mean / max(scale_life, 1.0)) if np.isfinite(fin_winkler_mean) else float("nan"),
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
    mean_life: Optional[float] = None,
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
    scale_life = (
        float(mean_life)
        if (mean_life is not None and float(mean_life) > 0.0)
        else float(np.mean([np.sum(unit_ids == u) for u in uniq]))
    )

    res: Dict[str, float] = {
        "pooled_cov": float(cov.mean()),
        "unit_cov_mean": float(u_cov.mean()),
        "unit_cov_q10": float(np.quantile(u_cov, 0.10)),
        "unit_margin_mean": float(u_margin.mean()),
        "unit_violation_mean": float(np.mean([viol[unit_ids == u].mean() for u in uniq])),
        "unit_pinball_mean": float(u_pb.mean()),
        "unit_norm_pinball_mean": float(u_pb.mean() / max(scale_life, 1.0)),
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


# ---------------------------------------------------------------------------
# 6. v12 Deep Frontiers: Theorem 6 Covariate-Shift Tilted DR-SurvUnit,
#    Conditional Coverage Dissection (Q1-Q4 & SSC), Teardown Audit Gamma,
#    and Fleet Operational Availability
# ---------------------------------------------------------------------------

def estimate_covariate_shift_weights(
    Z_cal: np.ndarray,
    Z_test: np.ndarray,
    n_folds: int = 5,
    w_clip: Tuple[float, float] = (0.35, 3.0),
    l2_c: float = 0.5,
    seed: int = 42,
    fold_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Strict out-of-fold cross-fitted density-ratio weights w_hat^{(-v)}(Z_k) = dP_test / dP_cal.

    Uses strictly unlabeled calibration covariates Z_cal and unlabeled test covariates Z_test
    (zero test labels), compressed via PCA + L2-regularized logistic domain classifier.
    Accepts optional shared `fold_ids` to synchronize cross-fitting with (G_hat^{(-v)}, m_hat^{(-v)})
    as required by Theorem 6. Returns strictly bounded weights in [w_clip[0], w_clip[1]].
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    Zc = np.asarray(Z_cal, dtype=np.float64)
    Zt = np.asarray(Z_test, dtype=np.float64)
    K = len(Zc)
    Kt = len(Zt)
    if K < 6 or Kt < 4:
        return np.ones(K, dtype=np.float64)

    if fold_ids is not None:
        fids = np.asarray(fold_ids, dtype=np.int64)
    else:
        fids = _make_random_folds(K, n_folds=n_folds, seed=seed)
    uniq_f = np.unique(fids)
    folds = [np.where(fids == fv)[0] for fv in uniq_f]

    w_oof = np.ones(K, dtype=np.float64)
    for v in range(len(folds)):
        va = folds[v]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != v])
        if len(va) == 0 or len(tr) < 3:
            continue
        X_tr = np.vstack([Zc[tr], Zt])
        y_tr = np.concatenate([np.zeros(len(tr), dtype=int), np.ones(Kt, dtype=int)])

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_va_s = sc.transform(Zc[va])

        n_comp = max(1, min(6, X_tr_s.shape[1], len(tr) - 1))
        if X_tr_s.shape[1] > n_comp:
            pca = PCA(n_components=n_comp, random_state=seed + v)
            X_tr_p = pca.fit_transform(X_tr_s)
            X_va_p = pca.transform(X_va_s)
        else:
            X_tr_p, X_va_p = X_tr_s, X_va_s

        clf = LogisticRegression(C=l2_c, max_iter=300, random_state=seed + v)
        clf.fit(X_tr_p, y_tr)
        p_va = np.clip(clf.predict_proba(X_va_p)[:, 1], 1e-4, 1.0 - 1e-4)
        ratio = (float(len(tr)) / float(Kt)) * (p_va / (1.0 - p_va))
        w_oof[va] = np.clip(ratio, w_clip[0], w_clip[1])

    return w_oof


def calibrate_weighted_cc_unit_cqr(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    unit_weights: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float, float]:
    """Complete-case density-ratio weighted conformal baseline (Tibshirani et al., NeurIPS 2019)."""
    w_all = np.asarray(unit_weights, dtype=np.float64)
    unc_idx = [k for k, cu in enumerate(cal_cens) if cu.event == 1]
    if len(unc_idx) == 0:
        return 0.0, 0.0, 0.0
    uids = [cal_cens[k].base.unit_id for k in unc_idx]
    w_u = np.maximum(w_all[unc_idx], 1e-8)

    def _w_unit_q(score_vec: np.ndarray, alpha_t: float) -> float:
        s_list, wt_list = [], []
        for uid, wk in zip(uids, w_u):
            m = cb_unc.unit_ids == uid
            if np.any(m):
                s_list.append(score_vec[m])
                wt_list.append(float(wk))
        if not s_list:
            return 0.0
        wt_raw = np.asarray(wt_list, dtype=np.float64)
        wt = wt_raw / max(float(np.sum(wt_raw)), 1e-12)
        all_s = np.concatenate(s_list)
        grid = np.linspace(float(np.percentile(all_s, 0.5)) - 2.0, float(np.max(all_s)) + 2.0, 240)
        cdf = np.zeros_like(grid)
        for sv, wk in zip(s_list, wt):
            cdf += wk * (sv[:, None] <= grid[None, :]).mean(axis=0)
        k_eff = float((np.sum(wt_raw) ** 2) / max(float(np.sum(wt_raw ** 2)), 1e-12))
        target = min((1.0 - alpha_t) * (k_eff + 1.0) / max(k_eff, 1.0), 0.995)
        idx = np.searchsorted(cdf, target, side="left")
        return float(grid[min(idx, len(grid) - 1)])

    s_lo2 = cb_unc.q_lo_2s - cb_unc.y_true
    s_hi2 = cb_unc.y_true - cb_unc.q_hi_2s
    s_lo1 = cb_unc.q_lo_1s - cb_unc.y_true
    return _w_unit_q(s_lo2, alpha / 2.0), _w_unit_q(s_hi2, alpha / 2.0), _w_unit_q(s_lo1, alpha)


def calibrate_ipcw_shift_cp(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    unit_weights: np.ndarray,
    alpha: float = 0.10,
    eta: float = 0.10,
    censoring_model: str = "cox",
) -> Tuple[float, float, float]:
    """Pure IPCW + density-ratio tilted conformal baseline using exact left-limit G_l(T_k)."""
    K = len(cal_cens)
    T = np.array([cu.observed_duration for cu in cal_cens], dtype=np.float64)
    D = np.array([cu.event for cu in cal_cens], dtype=int)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])
    if censoring_model == "cox" and np.any(D == 0):
        cox = CoxCensoringModel(l2_reg=2.0, max_components=3).fit(T, D, Z)
        ct, Gr = cox.censoring_table(Z)
        G_hat = np.ones(K, dtype=np.float64)
        for k in range(K):
            idx = int(np.searchsorted(ct, T[k], side="left")) - 1
            G_hat[k] = max(float(Gr[k, idx]) if idx >= 0 else 1.0, eta)
    elif np.any(D == 0):
        ct, Gr = km_censoring_table(T, D)
        G_hat = np.ones(K, dtype=np.float64)
        for k in range(K):
            idx = int(np.searchsorted(ct, T[k], side="left")) - 1
            G_hat[k] = max(float(Gr[0, idx]) if idx >= 0 else 1.0, eta)
    else:
        G_hat = np.ones(K, dtype=np.float64)

    w_comb = np.asarray(unit_weights, dtype=np.float64) / G_hat
    return calibrate_weighted_cc_unit_cqr(cal_cens, cb_unc, w_comb, alpha=alpha)


def estimate_teardown_gamma_audit(
    audited_violations: np.ndarray,
    obs_pred_probs: np.ndarray,
    conf_z: float = 0.5,
    gamma_cap: float = 2.5,
    car_sqrt_correction: bool = True,
) -> float:
    """Data-driven empirical MNAR sensitivity proxy Gamma_hat from periodic teardown audits.

    Under Gamma^{-1} <= dLambda*_C / dLambda^{obs}_C <= Gamma (Theorem 7),
    comparing audited censored outcomes against CAR-fitted uncensored donor estimates m_hat^{(-v)}
    experiences bidirectional O(Gamma^2) MNAR inflation; setting car_sqrt_correction=True takes
    the geometric square root sqrt(max(e_audit_ucb / e_CAR, m_CAR / m_audit_lcb)) to cancel
    CAR-donor bias and prevent artificial ceiling saturation.
    """
    aud_v = np.clip(np.asarray(audited_violations, dtype=np.float64), 0.0, 1.0)
    obs_m = np.clip(np.asarray(obs_pred_probs, dtype=np.float64), 1e-3, 1.0 - 1e-3)
    n_a = len(aud_v)
    if n_a == 0:
        return 1.0
    e_audit = float(np.mean(aud_v))
    e_obs = max(float(np.mean(1.0 - obs_m)), 0.02)
    m_obs = float(np.mean(obs_m))
    # Symmetric one-sided finite-sample SE cushion on audited violation rate
    se_e = float(np.sqrt(max(e_audit * (1.0 - e_audit), 1e-4) / max(n_a, 1)))
    e_audit_ucb = min(e_audit + conf_z * se_e, 0.95)
    m_audit_lcb = max(1.0 - e_audit_ucb, 0.05)
    raw_ratio = max(e_audit_ucb / e_obs, m_obs / m_audit_lcb, 1.0)
    est = float(np.sqrt(raw_ratio)) if car_sqrt_correction else float(raw_ratio)
    gamma_hat = max(1.0, min(est, gamma_cap))
    return float(gamma_hat)


def evaluate_conditional_diagnostics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    unit_ids: np.ndarray,
    unit_lifetimes: Dict[str, float],
) -> Dict[str, float]:
    """Rank-based Lifetime-Quartile Conditional Coverage (Q1 shortest -> Q4 longest) & SSC."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(upper, dtype=np.float64), lo)
    cov = ((y >= lo) & (y <= hi)).astype(np.float64)
    width = hi - lo

    uniq = np.unique(unit_ids)
    u_cov = np.array([cov[unit_ids == u].mean() for u in uniq], dtype=np.float64)
    u_life = np.array([float(unit_lifetimes.get(str(u), np.sum(unit_ids == u))) for u in uniq], dtype=np.float64)
    u_width = np.array([width[unit_ids == u].mean() for u in uniq], dtype=np.float64)

    res: Dict[str, float] = {}
    # 1. Rank-based Lifetime-Quartile Conditional Coverage (guaranteed non-empty even with ties)
    life_splits = np.array_split(np.argsort(u_life, kind="mergesort"), 4)
    q_covs = []
    for qi, idxs in enumerate(life_splits):
        val = float(u_cov[idxs].mean()) if len(idxs) > 0 else float(u_cov.mean())
        res[f"life_q{qi+1}_cov"] = val
        q_covs.append(val)
    res["life_q4_minus_q1"] = res["life_q4_cov"] - res["life_q1_cov"]
    res["life_worst_q_cov"] = float(min(q_covs))

    # 2. Rank-based Size-Stratified Coverage (SSC across 4 predicted interval-width quartiles)
    width_splits = np.array_split(np.argsort(u_width, kind="mergesort"), 4)
    ssc_covs = []
    for qi, idxs in enumerate(width_splits):
        val = float(u_cov[idxs].mean()) if len(idxs) > 0 else float(u_cov.mean())
        res[f"ssc_q{qi+1}_cov"] = val
        ssc_covs.append(val)
    res["ssc_worst_cov"] = float(min(ssc_covs))
    return res


def compute_operational_availability(
    mean_useful_life: float,
    failure_rate: float,
    downtime_preventive: float = 1.0,
    downtime_failure: float = 25.0,
) -> float:
    """Fleet Operational Availability A_op = E[Useful Life] / (E[Useful Life] + E[Downtime])."""
    u_life = max(float(mean_useful_life), 1e-6)
    pf = float(np.clip(failure_rate, 0.0, 1.0))
    mean_dt = downtime_preventive * (1.0 - pf) + downtime_failure * pf
    return float(u_life / (u_life + mean_dt))


# ---------------------------------------------------------------------------
# 7. v18 Deep Frontiers: Doubly-Orthogonal DR^2-SurvUnit-Shift (Upgraded Thm. 6),
#    Simultaneous Trajectory-Uniform Bands & Survival-Conditioned Landmarks (Thms. 4 & 8),
#    and Continuous Severity-Weighted Maintenance Evaluation
# ---------------------------------------------------------------------------

def _fit_cycle0_projection_weights(
    Z_tr: np.ndarray,
    Z_va: np.ndarray,
    Z_test: np.ndarray,
    g_tr_w: np.ndarray,
    unc_tr_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly out-of-fold cycle-0 outcome projection kernel weights W_va (n_va, n_d) & W_te (N_te, n_d).

    Fitted strictly on training fold Z_tr (uncensored donors weighted by IPCW g_tr_w), ensuring:
      - m0_hat^{(-v)}(q | z) in [0, 1] identically;
      - Exact telescoping m0_hat^{(-v)}(1 | z) == 1 identically;
      - Complete out-of-fold independence from validation fold I_v and test unit K+1.
    """
    sc = StandardScaler().fit(Z_tr)
    Zt_s = np.clip(sc.transform(Z_tr), -4.0, 4.0)
    Zv_s = np.clip(sc.transform(Z_va), -4.0, 4.0)
    Zte_s = np.clip(sc.transform(Z_test), -4.0, 4.0)
    d_idx = np.where(unc_tr_mask)[0]
    if len(d_idx) == 0:
        d_idx = np.arange(len(Z_tr))
    Zd = Zt_s[d_idx]
    wd = np.maximum(g_tr_w[d_idx], 1e-6)
    d2_dd = np.sum((Zd[:, None, :] - Zd[None, :, :]) ** 2, axis=2)
    pos = d2_dd[d2_dd > 0]
    bw = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1.0)

    def _norm_w(Zq: np.ndarray) -> np.ndarray:
        K_qd = np.exp(-0.5 * np.sum((Zq[:, None, :] - Zd[None, :, :]) ** 2, axis=2) / bw)
        W = K_qd * wd[None, :]
        Ws = W.sum(axis=1, keepdims=True)
        zr = Ws[:, 0] < 1e-12
        if np.any(zr):
            W[zr] = wd[None, :]
            Ws = W.sum(axis=1, keepdims=True)
        return W / Ws

    return _norm_w(Zv_s), _norm_w(Zte_s)


def calibrate_dr2_shift_tail(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    Z_test: np.ndarray,
    score_kind: str,
    alpha_tail: float,
    unit_weights: np.ndarray,
    eta: float = 0.10,
    censoring_model: str = "cox",
    stage_filter: Optional[int] = None,
    cal_stages_unc: Optional[np.ndarray] = None,
    cal_stages_all: Optional[np.ndarray] = None,
    min_unc_units: int = 6,
    rul_cap: Optional[float] = None,
    shrinkage_kappa: float = 12.0,
    n_folds: int = 5,
    n_grid: int = 240,
    tail_pi: bool = True,
    prefix_clip: bool = True,
    outcome_model: str = "rf_prox",
    m0_mode: str = "kernel",
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
    _ctx: Optional[Dict] = None,
) -> float:
    """Theorem 6: Doubly-Orthogonal DR^2-SurvUnit-Shift Conformal Quantile (supports Strict & Practical modes)."""
    _validate_strict_theory_args(strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau, _ctx=_ctx)
    ctx = _ctx if _ctx is not None else _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    K, T, D, unit_rows = ctx["K"], ctx["T"], ctx["D"], ctx["unit_rows"]
    tau_eff = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    use_tail_pi = False if strict_theory else bool(tail_pi)
    use_prefix_clip = False if strict_theory else bool(prefix_clip)
    Z_cal = np.vstack([cu.truncated_record.cond_vec for cu in cal_cens])
    Z_te = np.asarray(Z_test, dtype=np.float64)
    w_u = np.asarray(unit_weights, dtype=np.float64)
    w_norm = w_u / max(float(np.sum(w_u)), 1e-12)

    def _extract_scores(st_f: Optional[int]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        sc: Dict[str, np.ndarray] = {}
        A_ind = np.zeros(K, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            uid = cu.base.unit_id
            if cu.event == 1:
                if tau_eff is not None and cu.observed_duration > tau_eff:
                    continue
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
                if tau_eff is not None and cu.observed_duration > tau_eff:
                    continue
                m = cb_all.unit_ids == uid
                if st_f is not None and cal_stages_all is not None:
                    m = m & (cal_stages_all == st_f)
                if np.any(m):
                    A_ind[k] = 1.0
        return sc, A_ind

    glob_sc, _ = _extract_scores(None)
    if len(glob_sc) == 0:
        if diagnostics_out is not None:
            diagnostics_out[f"shift_{score_kind}_{'glob' if stage_filter is None else stage_filter}"] = {
                "empty_set_fallback": bool(strict_theory),
                "max_cdf": 0.0,
                "target": float(1.0 - float(alpha_tail)),
            }
        return float("inf") if strict_theory else 0.0
    if fixed_grid is not None:
        grid = np.asarray(fixed_grid, dtype=np.float64)
    else:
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

    def _compute_dr2_cdf(sc_dict: Dict[str, np.ndarray], A_ind: np.ndarray, st_f: Optional[int]) -> np.ndarray:
        is_stage = st_f is not None
        U_obs = np.zeros((K, Q), dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            if cu.event == 1 and cu.base.unit_id in sc_dict:
                U_obs[k] = (sc_dict[cu.base.unit_id][:, None] <= grid[None, :]).mean(axis=0)

        psi_num = np.zeros((K, Q), dtype=np.float64)
        psi_den = np.ones((K, 1), dtype=np.float64)
        m0_cal_num = np.zeros((K, Q), dtype=np.float64)
        m0_cal_den = np.ones((K, 1), dtype=np.float64)
        m0_te_num_acc = np.zeros(Q, dtype=np.float64)
        m0_te_den_acc = 0.0
        n_acc = 0.0

        if not ctx["has_censoring"]:
            fold_ids = _make_random_folds(K, n_folds=n_folds, seed=fold_seed) if strict_theory else _make_stratified_folds(T, D, n_folds=n_folds)
            V = int(np.max(fold_ids)) + 1
            for v in range(V):
                val_idx = np.where(fold_ids == v)[0]
                tr_idx = np.where(fold_ids != v)[0]
                if len(val_idx) == 0 or len(tr_idx) == 0:
                    continue
                psi_num[val_idx] = U_obs[val_idx]
                psi_den[val_idx, 0] = A_ind[val_idx]
                if m0_mode == "kernel":
                    W_va, W_te = _fit_cycle0_projection_weights(
                        Z_cal[tr_idx], Z_cal[val_idx], Z_te, np.ones(len(tr_idx)), np.ones(len(tr_idx), dtype=bool)
                    )
                    m0_cal_num[val_idx] = W_va @ U_obs[tr_idx]
                    m0_te_num_acc += float(len(val_idx)) * (W_te @ U_obs[tr_idx]).mean(axis=0)
                    if is_stage:
                        m0_cal_den[val_idx] = W_va @ A_ind[tr_idx, None]
                        m0_te_den_acc += float(len(val_idx)) * float((W_te @ A_ind[tr_idx, None]).mean())
                    else:
                        m0_te_den_acc += float(len(val_idx))
                    n_acc += float(len(val_idx))
        else:
            for fd in ctx["folds"]:
                val_idx = fd["val_idx"]
                tr_idx = fd["tr_idx"]
                c_times = fd["c_times"]
                G_r_va = fd["G_r_va"]
                M = len(c_times)
                T_va, D_va = T[val_idx], D[val_idx]
                if M == 0:
                    fb = fd.get("fallback_donors_orig", tr_idx)
                    m_eu = np.broadcast_to(U_obs[fb].mean(axis=0, keepdims=True), (len(val_idx), Q)).copy() if len(fb) > 0 else np.zeros((len(val_idx), Q))
                    m_ea = np.broadcast_to(A_ind[fb, None].mean(axis=0, keepdims=True), (len(val_idx), 1)).copy() if len(fb) > 0 else np.ones((len(val_idx), 1))
                    psi_num[val_idx] = martingale_aipcw_unit_values(T_va, D_va, U_obs[val_idx], np.zeros((len(val_idx), 0, Q)), c_times, G_r_va, eta=eta, m_at_early_cens=m_eu, fixed_tau=tau_eff)
                    if is_stage:
                        psi_den[val_idx] = martingale_aipcw_unit_values(T_va, D_va, A_ind[val_idx, None], np.zeros((len(val_idx), 0, 1)), c_times, G_r_va, eta=eta, m_at_early_cens=m_ea, fixed_tau=tau_eff)
                else:
                    n_va = len(val_idx)
                    m_num = np.zeros((n_va, M, Q), dtype=np.float64)
                    m_den = np.ones((n_va, M, 1), dtype=np.float64)
                    for j, t_j in enumerate(c_times):
                        donors_orig = fd["donors_orig_per_j"][j]
                        pred_u = fd["weights_per_j"][j] @ U_obs[donors_orig]
                        if score_kind == "hi2" and use_prefix_clip:
                            for pi, k_orig in enumerate(val_idx):
                                if T_va[pi] >= t_j:
                                    cyc, yp, _, qh, st_k = unit_rows[int(k_orig)]
                                    obs_m = (cyc <= t_j) & (st_k == st_f) if is_stage else (cyc <= t_j)
                                    if np.any(obs_m):
                                        y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                                        if rul_cap is not None:
                                            y_min = np.minimum(y_min, float(rul_cap))
                                        det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                                        obs_all = cyc <= t_j
                                        y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                                        omega = min(1.0, float(t_j) / (float(t_j) + max(y_now, 1.0)))
                                        pred_u[pi] = omega * np.minimum(pred_u[pi], det_pref) + (1.0 - omega) * pred_u[pi]
                        m_num[:, j, :] = pred_u
                        if is_stage:
                            pred_a = fd["weights_per_j"][j] @ A_ind[donors_orig, None]
                            if tau_eff is None:
                                reached = np.array(
                                    [np.any((unit_rows[int(k_orig)][0] <= t_j) & (unit_rows[int(k_orig)][4] == st_f)) for k_orig in val_idx],
                                    dtype=bool,
                                )
                                pred_a[reached, 0] = 1.0
                            m_den[:, j, :] = pred_a
                    val_tw = fd.get("val_T_weights")
                    val_td = fd.get("val_T_donors_orig")
                    m_T_u = np.zeros((n_va, Q), dtype=np.float64)
                    m_T_a = np.ones((n_va, 1), dtype=np.float64)
                    for pi, k_orig in enumerate(val_idx):
                        t_v = float(T_va[pi])
                        pu_v = (val_tw[pi] @ U_obs[val_td[pi]]) if (val_tw is not None and val_td is not None) else m_num[pi, 0, :].copy()
                        if score_kind == "hi2" and use_prefix_clip:
                            cyc, yp, _, qh, st_k = unit_rows[int(k_orig)]
                            obs_m = (cyc <= t_v) & (st_k == st_f) if is_stage else (cyc <= t_v)
                            if np.any(obs_m):
                                y_min = np.maximum(t_v - cyc[obs_m], 0.0)
                                if rul_cap is not None:
                                    y_min = np.minimum(y_min, float(rul_cap))
                                det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                                obs_all = cyc <= t_v
                                y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                                omega = min(1.0, t_v / (t_v + max(y_now, 1.0)))
                                pu_v = omega * np.minimum(pu_v, det_pref) + (1.0 - omega) * pu_v
                        m_T_u[pi] = pu_v
                        if is_stage:
                            pa_v = float((val_tw[pi] @ A_ind[val_td[pi], None])[0]) if (val_tw is not None and val_td is not None) else float(m_den[pi, 0, 0])
                            if tau_eff is None:
                                cyc, _, _, _, st_k = unit_rows[int(k_orig)]
                                if np.any((cyc <= t_v) & (st_k == st_f)):
                                    pa_v = 1.0
                            m_T_a[pi, 0] = pa_v
                    psi_num[val_idx] = martingale_aipcw_unit_values(T_va, D_va, U_obs[val_idx], m_num, c_times, G_r_va, eta=eta, m_at_early_cens=m_T_u, fixed_tau=tau_eff, m_at_T=m_T_u)
                    if is_stage:
                        psi_den[val_idx] = martingale_aipcw_unit_values(T_va, D_va, A_ind[val_idx, None], m_den, c_times, G_r_va, eta=eta, m_at_early_cens=m_T_a, fixed_tau=tau_eff, m_at_T=m_T_a)

                if m0_mode == "kernel":
                    T_tr, D_tr = T[tr_idx], D[tr_idx]
                    unc_tr = (D_tr == 1)
                    # Out-of-fold IPCW weights on training fold for unbiased cycle-0 conditional CDF projection
                    if M > 0:
                        if censoring_model == "dyn_cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
                            dyn_seqs_tr, cyc_seqs_tr = [], []
                            for k_o in tr_idx:
                                cyc_u, yp_u, _, _, _ = unit_rows[int(k_o)]
                                cu_k = cal_cens[int(k_o)]
                                idx_hi = np.clip(np.searchsorted(cu_k.truncated_record.cycles, cyc_u), 0, len(cu_k.truncated_record.hi) - 1)
                                dyn_seqs_tr.append(np.column_stack([cu_k.truncated_record.hi[idx_hi], yp_u]))
                                cyc_seqs_tr.append(cyc_u)
                            d_tr_m = DynamicCoxCensoringModel(l2_reg=4.0).fit(T_tr, D_tr, dyn_seqs_tr, Z_cal[tr_idx], cyc_seqs=cyc_seqs_tr)
                            ct_tr, Gr_tr = d_tr_m.censoring_table(dyn_seqs_tr, Z_cal[tr_idx], cyc_seqs=cyc_seqs_tr)
                        elif censoring_model == "cox" and len(T_tr) >= 12 and int((1 - D_tr).sum()) >= 3:
                            ct_tr, Gr_tr = CoxCensoringModel(l2_reg=2.0, max_components=3).fit(T_tr, D_tr, Z_cal[tr_idx]).censoring_table(Z_cal[tr_idx])
                        else:
                            ct_tr, Gr_tr = km_censoring_table(T_tr, D_tr)
                        g_tr_w = np.ones(len(tr_idx), dtype=np.float64)
                        if len(ct_tr) > 0:
                            G_safe = np.maximum(Gr_tr, float(eta))
                            for pi in range(len(tr_idx)):
                                je = int(np.searchsorted(ct_tr, T_tr[pi], side="left"))
                                g_tr_w[pi] = 1.0 / (float(G_safe[pi if Gr_tr.shape[0] > 1 else 0, je - 1]) if je > 0 else 1.0)
                    else:
                        g_tr_w = np.ones(len(tr_idx), dtype=np.float64)
                    d_orig = tr_idx[unc_tr] if np.any(unc_tr) else tr_idx
                    W_va, W_te = _fit_cycle0_projection_weights(Z_cal[tr_idx], Z_cal[val_idx], Z_te, g_tr_w, unc_tr)
                    m0_cal_num[val_idx] = W_va @ U_obs[d_orig]
                    m0_te_num_acc += float(len(val_idx)) * (W_te @ U_obs[d_orig]).mean(axis=0)
                    if is_stage:
                        m0_cal_den[val_idx] = W_va @ A_ind[d_orig, None]
                        m0_te_den_acc += float(len(val_idx)) * float((W_te @ A_ind[d_orig, None]).mean())
                    else:
                        m0_te_den_acc += float(len(val_idx))
                    n_acc += float(len(val_idx))

        if m0_mode == "kernel" and n_acc > 0.0:
            m0_te_num = m0_te_num_acc / n_acc
            num = m0_te_num + np.sum(w_norm[:, None] * (psi_num - m0_cal_num), axis=0)
            if is_stage:
                m0_te_den = m0_te_den_acc / n_acc
                den = max(float(m0_te_den + np.sum(w_norm * (psi_den[:, 0] - m0_cal_den[:, 0]))), 0.05)
                f_raw = num / den
            else:
                f_raw = num
        else:
            num = np.sum(w_norm[:, None] * psi_num, axis=0)
            if is_stage:
                den = max(float(np.sum(w_norm * psi_den[:, 0])), 0.05)
                f_raw = num / den
            else:
                f_raw = num

        return IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), f_raw)

    f_glob = _compute_dr2_cdf(glob_sc, np.ones(K, dtype=np.float64), st_f=None)
    if stage_filter is not None:
        st_sc, A_st = _extract_scores(stage_filter)
        ku_st = len(st_sc)
        if ku_st >= min_unc_units:
            f_st = _compute_dr2_cdf(st_sc, A_st, st_f=stage_filter)
            gamma = (ku_st - 4.0) / (ku_st - 4.0 + max(float(shrinkage_kappa), 1e-6)) if shrinkage_kappa > 0 else 1.0
            f_use = gamma * f_st + (1.0 - gamma) * f_glob
        else:
            f_use = f_glob
    else:
        f_use = f_glob

    if use_tail_pi and score_kind == "hi2" and ctx["has_censoring"]:
        tau_cal, p_cal_tail = estimate_calibration_tail_prob(cal_cens, eta=eta)
        oof_g = ctx.get("oof_g_at_T", np.ones(K, dtype=np.float64))
        if ctx.get("censoring_model", "km") != "km":
            boundary = (D == 0) & ((oof_g <= float(eta) + 1e-6) | (T >= tau_cal - 1e-9))
            b_unw = float(np.mean(boundary))
            b_mass = float(np.sum(w_norm[boundary]))
            p_scaled = p_cal_tail * (b_mass / b_unw) if b_unw > 0.0 else p_cal_tail
            p_eff = min(max(p_scaled, b_mass), 0.50)
        else:
            boundary = (D == 0) & (T >= tau_cal - 1e-9)
            b_unw = float(np.mean(boundary))
            b_mass = float(np.sum(w_norm[boundary]))
            p_eff = min(p_cal_tail * (b_mass / b_unw), 0.50) if b_unw > 0.0 else p_cal_tail
        if p_eff > 1e-6 and np.any(boundary):
            tail_cdfs, tail_ws = [], []
            for k in np.where(boundary)[0]:
                cyc, _, _, qh, _ = unit_rows[int(k)]
                if len(cyc) > 0:
                    y_min = np.maximum(T[int(k)] - cyc, 0.0)
                    if rul_cap is not None:
                        y_min = np.minimum(y_min, float(rul_cap))
                    tail_cdfs.append(((y_min - qh)[:, None] <= grid[None, :]).mean(axis=0))
                    tail_ws.append(float(w_u[int(k)]))
            if tail_cdfs:
                w_arr = np.asarray(tail_ws, dtype=np.float64)
                w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                f_det_tail = np.sum(w_arr[:, None] * np.asarray(tail_cdfs, dtype=np.float64), axis=0)
                f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(
                    np.arange(Q), (1.0 - p_eff) * f_use + p_eff * f_det_tail
                )

    if strict_theory:
        target = 1.0 - float(alpha_tail)
    else:
        k_eff = float((np.sum(w_u) ** 2) / max(float(np.sum(w_u ** 2)), 1e-12))
        target = min((1.0 - alpha_tail) * (k_eff + 1.0) / max(k_eff, 1.0), 0.995)
    idx = int(np.searchsorted(f_use, target, side="left"))
    is_empty = bool(idx >= Q)
    if diagnostics_out is not None:
        diagnostics_out[f"shift_{score_kind}_{'glob' if stage_filter is None else stage_filter}"] = {
            "empty_set_fallback": is_empty,
            "max_cdf": float(f_use[-1]),
            "target": float(target),
        }
    if is_empty and strict_theory:
        return float("inf")
    return float(grid[min(idx, Q - 1)])


def calibrate_dr2_shift_stage_cp(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    cal_stages_unc: np.ndarray,
    cal_stages_all: np.ndarray,
    Z_test: np.ndarray,
    unit_weights: np.ndarray,
    alpha: float = 0.10,
    eta: float = 0.10,
    censoring_model: str = "cox",
    stage_adaptive: bool = True,
    min_unc_units: int = 6,
    rul_cap: Optional[float] = None,
    shrinkage_kappa: float = 12.0,
    n_folds: int = 5,
    tail_pi: bool = True,
    prefix_clip: bool = True,
    outcome_model: str = "rf_prox",
    m0_mode: str = "kernel",
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]:
    """Full Doubly-Orthogonal DR^2-SurvUnit-Shift calibrator returning stage maps (supports Strict & Practical modes)."""
    _validate_strict_theory_args(strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau)
    ctx = _precompute_dr_kernel_context(
        cal_cens, cb_all, cal_stages_all, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    kw = dict(
        eta=eta, censoring_model=censoring_model, rul_cap=rul_cap, shrinkage_kappa=shrinkage_kappa,
        n_folds=n_folds, tail_pi=tail_pi, prefix_clip=prefix_clip, outcome_model=outcome_model,
        m0_mode=m0_mode, strict_theory=strict_theory, fixed_grid=fixed_grid, fixed_tau=fixed_tau,
        allow_unbounded_tau=allow_unbounded_tau, fold_seed=fold_seed, diagnostics_out=diagnostics_out, _ctx=ctx,
    )
    q_lo_g = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "lo2", alpha / 2.0, unit_weights, **kw)
    q_hi_g = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "hi2", alpha / 2.0, unit_weights, **kw)
    q_1s_g = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "lo1", alpha, unit_weights, **kw)
    if not stage_adaptive:
        return {-1: q_lo_g}, {-1: q_hi_g}, {-1: q_1s_g}

    q_lo_m, q_hi_m, q_1s_m = {-1: q_lo_g}, {-1: q_hi_g}, {-1: q_1s_g}
    for g in np.unique(cal_stages_all):
        gi = int(g)
        skw = dict(
            stage_filter=gi, cal_stages_unc=cal_stages_unc, cal_stages_all=cal_stages_all,
            min_unc_units=min_unc_units, **kw,
        )
        q_lo_m[gi] = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "lo2", alpha / 2.0, unit_weights, **skw)
        q_hi_m[gi] = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "hi2", alpha / 2.0, unit_weights, **skw)
        q_1s_m[gi] = calibrate_dr2_shift_tail(cal_cens, cb_unc, cb_all, Z_test, "lo1", alpha, unit_weights, **skw)
    return q_lo_m, q_hi_m, q_1s_m


def calibrate_dr_survunit_band(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    alpha: float = 0.10,
    eta: float = 0.10,
    censoring_model: str = "km",
    rul_cap: Optional[float] = None,
    n_folds: int = 5,
    n_grid: int = 240,
    outcome_model: str = "rf_prox",
    tail_pi: bool = True,
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
) -> Tuple[float, float, float]:
    """Simultaneous Trajectory-Uniform Conformal Band (DR-SurvUnit-Band, Theorem 4).

    Supports both `strict_theory=True` (exact Theorem 4: data-independent random folds,
    mandatory training-fixed grid/tau, `tail_pi=False`, nominal `1-alpha_tail`, and `inf(emptyset)=+inf`)
    and `strict_theory=False` (practical finite-grid approximation, recording empty-set fallback).
    """
    _validate_strict_theory_args(strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau)
    ctx = _precompute_dr_kernel_context(
        cal_cens, cb_all, None, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    K, T, D, unit_rows = ctx["K"], ctx["T"], ctx["D"], ctx["unit_rows"]
    tau_eff = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    use_tail_pi = False if strict_theory else bool(tail_pi)

    def _fit_sup_tail(score_kind: str, alpha_tail: float) -> float:
        sup_vals = np.full(K, np.nan, dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            if cu.event == 1 and (tau_eff is None or float(T[k]) <= tau_eff):
                m = cb_unc.unit_ids == cu.base.unit_id
                if np.any(m):
                    if score_kind == "lo2":
                        sv = cb_unc.q_lo_2s[m] - cb_unc.y_true[m]
                    elif score_kind == "hi2":
                        sv = cb_unc.y_true[m] - cb_unc.q_hi_2s[m]
                    else:
                        sv = cb_unc.q_lo_1s[m] - cb_unc.y_true[m]
                    sup_vals[k] = float(np.max(sv))
        valid = np.isfinite(sup_vals)
        if not np.any(valid):
            if diagnostics_out is not None:
                diagnostics_out[f"band_{score_kind}"] = {
                    "empty_set_fallback": bool(strict_theory),
                    "max_cdf": 0.0,
                    "target": float(1.0 - float(alpha_tail)),
                    "positivity_clip_frac": float(ctx.get("positivity_clip_frac", 0.0)),
                }
            return float("inf") if strict_theory else 0.0
        if fixed_grid is not None:
            grid = np.asarray(fixed_grid, dtype=np.float64)
        else:
            lo_g = float(np.min(sup_vals[valid])) - 5.0
            hi_g = float(np.max(sup_vals[valid])) + max(5.0, 0.15 * abs(float(np.max(sup_vals[valid]))))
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
        U_obs = np.zeros((K, Q), dtype=np.float64)
        for k in np.where(valid)[0]:
            U_obs[k] = (sup_vals[k] <= grid).astype(np.float64)

        if not ctx["has_censoring"]:
            f_use = U_obs.mean(axis=0)
        else:
            psi = np.zeros((K, Q), dtype=np.float64)
            for fd in ctx["folds"]:
                val_idx = fd["val_idx"]
                c_times = fd["c_times"]
                G_r_va = fd["G_r_va"]
                M = len(c_times)
                T_va, D_va = T[val_idx], D[val_idx]
                fb = fd.get("fallback_donors_orig", fd["tr_idx"])
                m_early = (
                    np.broadcast_to(U_obs[fb].mean(axis=0, keepdims=True), (len(val_idx), Q)).copy()
                    if len(fb) > 0 else np.zeros((len(val_idx), Q), dtype=np.float64)
                )
                if score_kind == "hi2":
                    for pi, k_orig in enumerate(val_idx):
                        cyc, _, _, qh, _ = unit_rows[int(k_orig)]
                        obs_m = cyc <= T_va[pi]
                        if np.any(obs_m):
                            y_min = np.maximum(T_va[pi] - cyc[obs_m], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            m_early[pi, grid < float(np.max(y_min - qh[obs_m]))] = 0.0
                if M == 0:
                    psi[val_idx] = martingale_aipcw_unit_values(
                        T_va, D_va, U_obs[val_idx], np.zeros((len(val_idx), 0, Q)), c_times, G_r_va,
                        eta=eta, m_at_early_cens=m_early, fixed_tau=tau_eff,
                    )
                    continue
                n_va = len(val_idx)
                m_va = np.zeros((n_va, M, Q), dtype=np.float64)
                for j, t_j in enumerate(c_times):
                    donors_orig = fd["donors_orig_per_j"][j]
                    pred_u = fd["weights_per_j"][j] @ U_obs[donors_orig]
                    if score_kind == "hi2":
                        for pi, k_orig in enumerate(val_idx):
                            if T_va[pi] >= t_j:
                                cyc, _, _, qh, _ = unit_rows[int(k_orig)]
                                obs_m = cyc <= t_j
                                if np.any(obs_m):
                                    y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                                    if rul_cap is not None:
                                        y_min = np.minimum(y_min, float(rul_cap))
                                    s_pref_sup = float(np.max(y_min - qh[obs_m]))
                                    pred_u[pi, grid < s_pref_sup] = 0.0
                    m_va[:, j, :] = pred_u
                val_tw = fd.get("val_T_weights")
                val_td = fd.get("val_T_donors_orig")
                m_T_va = np.zeros((n_va, Q), dtype=np.float64)
                for pi, k_orig in enumerate(val_idx):
                    t_v = float(T_va[pi])
                    pu_v = (val_tw[pi] @ U_obs[val_td[pi]]) if (val_tw is not None and val_td is not None) else m_early[pi].copy()
                    if score_kind == "hi2":
                        cyc, _, _, qh, _ = unit_rows[int(k_orig)]
                        obs_m = cyc <= t_v
                        if np.any(obs_m):
                            y_min = np.maximum(t_v - cyc[obs_m], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            pu_v[grid < float(np.max(y_min - qh[obs_m]))] = 0.0
                    m_T_va[pi] = pu_v
                psi[val_idx] = martingale_aipcw_unit_values(
                    T_va, D_va, U_obs[val_idx], m_va, c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_T_va, fixed_tau=tau_eff, m_at_T=m_T_va,
                )
            f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), psi.mean(axis=0))

        if use_tail_pi and score_kind == "hi2" and ctx["has_censoring"]:
            tau_cal, p_cal_tail = estimate_calibration_tail_prob(cal_cens, eta=eta)
            oof_g = ctx.get("oof_g_at_T", np.ones(K, dtype=np.float64))
            boundary = (D == 0) & ((oof_g <= float(eta) + 1e-6) | (T >= tau_cal - 1e-9)) if censoring_model != "km" else (D == 0) & (T >= tau_cal - 1e-9)
            p_eff = min(max(p_cal_tail, float(np.mean(boundary))) if censoring_model != "km" else p_cal_tail, 0.50)
            if p_eff > 1e-6 and np.any(boundary):
                tail_cdfs = []
                for k in np.where(boundary)[0]:
                    cyc, _, _, qh, _ = unit_rows[int(k)]
                    if len(cyc) > 0:
                        y_min = np.maximum(T[int(k)] - cyc, 0.0)
                        if rul_cap is not None:
                            y_min = np.minimum(y_min, float(rul_cap))
                        tail_cdfs.append((float(np.max(y_min - qh)) <= grid).astype(np.float64))
                if tail_cdfs:
                    f_det = np.mean(np.asarray(tail_cdfs, dtype=np.float64), axis=0)
                    f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(
                        np.arange(Q), (1.0 - p_eff) * f_use + p_eff * f_det
                    )

        target = (1.0 - float(alpha_tail)) if strict_theory else min((1.0 - alpha_tail) * (K + 1.0) / max(K, 1), 0.995)
        idx = int(np.searchsorted(f_use, target, side="left"))
        is_empty = idx >= Q
        if diagnostics_out is not None:
            diagnostics_out[f"band_{score_kind}"] = {
                "empty_set_fallback": bool(is_empty),
                "max_cdf": float(f_use[-1]) if Q > 0 else 0.0,
                "target": float(target),
                "positivity_clip_frac": float(ctx.get("positivity_clip_frac", 0.0)),
            }
        if is_empty and strict_theory:
            return float("inf")
        return float(grid[min(idx, Q - 1)])

    return _fit_sup_tail("lo2", alpha / 2.0), _fit_sup_tail("hi2", alpha / 2.0), _fit_sup_tail("lo1", alpha)


def evaluate_simultaneous_bands(
    y_true: np.ndarray,
    lower2: np.ndarray,
    upper2: np.ndarray,
    lower1: np.ndarray,
    unit_ids: np.ndarray,
    alpha: float = 0.10,
    mean_life: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate exact simultaneous trajectory-wide coverage P(forall t <= E_k), finite band rate, and width."""
    y = np.asarray(y_true, dtype=np.float64)
    lo2 = np.maximum(np.asarray(lower2, dtype=np.float64), 0.0)
    hi2 = np.maximum(np.asarray(upper2, dtype=np.float64), lo2)
    lo1 = np.maximum(np.asarray(lower1, dtype=np.float64), 0.0)
    uniq = np.unique(unit_ids)
    sim_cov2, sim_cov1, norm_wid, fin_wid, fin_flags, avg_cov2 = [], [], [], [], [], []
    scale_life = float(mean_life) if (mean_life is not None and mean_life > 0) else float(np.mean([np.sum(unit_ids == u) for u in uniq]))
    for u in uniq:
        m = unit_ids == u
        c2 = (y[m] >= lo2[m]) & (y[m] <= hi2[m])
        c1 = y[m] >= lo1[m]
        is_fin = bool(np.all(np.isfinite(hi2[m])))
        fin_flags.append(1.0 if is_fin else 0.0)
        sim_cov2.append(1.0 if bool(np.all(c2)) else 0.0)
        sim_cov1.append(1.0 if bool(np.all(c1)) else 0.0)
        avg_cov2.append(float(np.mean(c2)))
        if is_fin:
            w_u = float(np.mean(hi2[m] - lo2[m])) / max(scale_life, 1.0)
            norm_wid.append(w_u)
            fin_wid.append(w_u)
        else:
            norm_wid.append(float("inf"))
    return {
        "sim_cov2": float(np.mean(sim_cov2)),
        "sim_cov1": float(np.mean(sim_cov1)),
        "avg_cov2": float(np.mean(avg_cov2)),
        "finite_band_rate": float(np.mean(fin_flags)),
        "norm_band_width": float(np.mean(norm_wid)),
        "finite_norm_band_width": float(np.mean(fin_wid)) if len(fin_wid) > 0 else float("nan"),
        "n_units": int(len(uniq)),
    }


def calibrate_dr_survunit_landmark(
    cal_cens: List[CensoredUnitRecord],
    cb_unc,
    cb_all,
    t0: float,
    alpha: float = 0.10,
    eta: float = 0.10,
    censoring_model: str = "km",
    rul_cap: Optional[float] = None,
    n_folds: int = 5,
    n_grid: int = 240,
    outcome_model: str = "rf_prox",
    tail_pi: bool = True,
    prefix_clip: bool = True,
    strict_theory: bool = False,
    fixed_grid: Optional[np.ndarray] = None,
    fixed_tau: Optional[float] = None,
    allow_unbounded_tau: bool = False,
    fold_seed: int = 42,
    diagnostics_out: Optional[Dict] = None,
) -> Tuple[float, float, float]:
    """Dynamic Online Survival-Conditioned Landmark Ratio-AIPCW Calibrator on {E_{K+1} > t0} (Theorem 8)."""
    _validate_strict_theory_args(strict_theory, fixed_grid, fixed_tau, allow_unbounded_tau)
    ctx = _precompute_dr_kernel_context(
        cal_cens, cb_all, None, eta=eta, censoring_model=censoring_model,
        rul_cap=rul_cap, n_folds=n_folds, outcome_model=outcome_model,
        strict_theory=strict_theory, fold_seed=fold_seed,
    )
    K, T, D, unit_rows = ctx["K"], ctx["T"], ctx["D"], ctx["unit_rows"]
    tau_eff = float(fixed_tau) if (fixed_tau is not None and np.isfinite(fixed_tau)) else None
    use_tail_pi = False if strict_theory else bool(tail_pi)
    use_prefix_clip = False if strict_theory else bool(prefix_clip)
    A_ind = ((T > float(t0)) & (True if tau_eff is None else (T <= tau_eff))).astype(np.float64)

    def _fit_lm_tail(score_kind: str, alpha_tail: float) -> float:
        sc: Dict[str, np.ndarray] = {}
        for k, cu in enumerate(cal_cens):
            if cu.event == 1 and cu.observed_duration > float(t0) and (tau_eff is None or cu.observed_duration <= tau_eff):
                m = (cb_unc.unit_ids == cu.base.unit_id) & (cb_unc.cycles > float(t0))
                if np.any(m):
                    if score_kind == "lo2":
                        sc[cu.base.unit_id] = cb_unc.q_lo_2s[m] - cb_unc.y_true[m]
                    elif score_kind == "hi2":
                        sc[cu.base.unit_id] = cb_unc.y_true[m] - cb_unc.q_hi_2s[m]
                    else:
                        sc[cu.base.unit_id] = cb_unc.q_lo_1s[m] - cb_unc.y_true[m]
        if len(sc) < 3:
            if diagnostics_out is not None:
                diagnostics_out[f"lm_{score_kind}_global_fallback"] = True
            if strict_theory:
                return float("inf")
            return calibrate_dr_survunit_tail(
                cal_cens, cb_unc, cb_all, score_kind, alpha_tail, eta=eta,
                censoring_model=censoring_model, rul_cap=rul_cap, n_folds=n_folds,
                tail_pi=use_tail_pi, outcome_model=outcome_model, _ctx=ctx,
            )
        if fixed_grid is not None:
            grid = np.asarray(fixed_grid, dtype=np.float64)
        else:
            all_s = np.concatenate(list(sc.values()))
            lo_g = float(np.percentile(all_s, 0.5)) - 5.0
            hi_g = float(np.max(all_s)) + max(5.0, 0.12 * abs(float(np.max(all_s))))
            if score_kind == "hi2":
                for k, cu in enumerate(cal_cens):
                    if cu.event == 0 and cu.observed_duration > float(t0):
                        cyc, _, _, qh, _ = unit_rows[k]
                        om = cyc > float(t0)
                        if np.any(om):
                            y_min = np.maximum(cu.observed_duration - cyc[om], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            hi_g = max(hi_g, float(np.max(y_min - qh[om])) + 5.0)
            grid = np.linspace(lo_g, hi_g, n_grid)
        Q = len(grid)
        U_obs = np.zeros((K, Q), dtype=np.float64)
        for k, cu in enumerate(cal_cens):
            if cu.event == 1 and cu.base.unit_id in sc:
                U_obs[k] = (sc[cu.base.unit_id][:, None] <= grid[None, :]).mean(axis=0)

        if not ctx["has_censoring"]:
            f_use = np.clip(U_obs.mean(axis=0) / max(float(A_ind.mean()), 0.05), 0.0, 1.0)
        else:
            psi_num = np.zeros((K, Q), dtype=np.float64)
            psi_den = np.zeros((K, 1), dtype=np.float64)
            for fd in ctx["folds"]:
                val_idx = fd["val_idx"]
                c_times = fd["c_times"]
                G_r_va = fd["G_r_va"]
                M = len(c_times)
                T_va, D_va = T[val_idx], D[val_idx]
                fb = fd.get("fallback_donors_orig", fd["tr_idx"])
                m_eu = np.broadcast_to(U_obs[fb].mean(axis=0, keepdims=True), (len(val_idx), Q)).copy() if len(fb) > 0 else np.zeros((len(val_idx), Q))
                m_ea = np.broadcast_to(A_ind[fb, None].mean(axis=0, keepdims=True), (len(val_idx), 1)).copy() if len(fb) > 0 else np.ones((len(val_idx), 1))
                if tau_eff is None:
                    m_ea[T_va >= float(t0), 0] = 1.0
                if M == 0:
                    psi_num[val_idx] = martingale_aipcw_unit_values(
                        T_va, D_va, U_obs[val_idx], np.zeros((len(val_idx), 0, Q)), c_times, G_r_va,
                        eta=eta, m_at_early_cens=m_eu, fixed_tau=tau_eff,
                    )
                    psi_den[val_idx] = martingale_aipcw_unit_values(
                        T_va, D_va, A_ind[val_idx, None], np.zeros((len(val_idx), 0, 1)), c_times, G_r_va,
                        eta=eta, m_at_early_cens=m_ea, fixed_tau=tau_eff,
                    )
                    continue
                n_va = len(val_idx)
                m_num = np.zeros((n_va, M, Q), dtype=np.float64)
                m_den = np.zeros((n_va, M, 1), dtype=np.float64)
                for j, t_j in enumerate(c_times):
                    donors_orig = fd["donors_orig_per_j"][j]
                    pred_u = fd["weights_per_j"][j] @ U_obs[donors_orig]
                    pred_a = fd["weights_per_j"][j] @ A_ind[donors_orig, None]
                    if tau_eff is None and float(t_j) >= float(t0):
                        pred_a[:] = 1.0
                    if score_kind == "hi2" and use_prefix_clip and float(t_j) > float(t0):
                        for pi, k_orig in enumerate(val_idx):
                            if T_va[pi] >= t_j:
                                cyc, yp, _, qh, _ = unit_rows[int(k_orig)]
                                obs_m = (cyc > float(t0)) & (cyc <= t_j)
                                if np.any(obs_m):
                                    y_min = np.maximum(t_j - cyc[obs_m], 0.0)
                                    if rul_cap is not None:
                                        y_min = np.minimum(y_min, float(rul_cap))
                                    det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                                    obs_all = cyc <= t_j
                                    y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                                    omega = min(1.0, float(t_j - t0) / (float(t_j - t0) + max(y_now, 1.0)))
                                    pred_u[pi] = omega * np.minimum(pred_u[pi], det_pref) + (1.0 - omega) * pred_u[pi]
                    m_num[:, j, :] = pred_u
                    m_den[:, j, :] = pred_a
                val_tw = fd.get("val_T_weights")
                val_td = fd.get("val_T_donors_orig")
                m_T_u = np.zeros((n_va, Q), dtype=np.float64)
                m_T_a = np.zeros((n_va, 1), dtype=np.float64)
                for pi, k_orig in enumerate(val_idx):
                    t_v = float(T_va[pi])
                    pu_v = (val_tw[pi] @ U_obs[val_td[pi]]) if (val_tw is not None and val_td is not None) else m_num[pi, 0, :].copy()
                    pa_v = float((val_tw[pi] @ A_ind[val_td[pi], None])[0]) if (val_tw is not None and val_td is not None) else float(m_den[pi, 0, 0])
                    if tau_eff is None and t_v >= float(t0):
                        pa_v = 1.0
                    if score_kind == "hi2" and use_prefix_clip and t_v > float(t0):
                        cyc, yp, _, qh, _ = unit_rows[int(k_orig)]
                        obs_m = (cyc > float(t0)) & (cyc <= t_v)
                        if np.any(obs_m):
                            y_min = np.maximum(t_v - cyc[obs_m], 0.0)
                            if rul_cap is not None:
                                y_min = np.minimum(y_min, float(rul_cap))
                            det_pref = ((y_min - qh[obs_m])[:, None] <= grid[None, :]).mean(axis=0)
                            obs_all = cyc <= t_v
                            y_now = float(yp[obs_all][-1]) if np.any(obs_all) else 1.0
                            omega = min(1.0, (t_v - float(t0)) / ((t_v - float(t0)) + max(y_now, 1.0)))
                            pu_v = omega * np.minimum(pu_v, det_pref) + (1.0 - omega) * pu_v
                    m_T_u[pi] = pu_v
                    m_T_a[pi, 0] = pa_v
                psi_num[val_idx] = martingale_aipcw_unit_values(
                    T_va, D_va, U_obs[val_idx], m_num, c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_T_u, fixed_tau=tau_eff, m_at_T=m_T_u,
                )
                psi_den[val_idx] = martingale_aipcw_unit_values(
                    T_va, D_va, A_ind[val_idx, None], m_den, c_times, G_r_va,
                    eta=eta, m_at_early_cens=m_T_a, fixed_tau=tau_eff, m_at_T=m_T_a,
                )
            den = max(float(np.mean(psi_den)), 0.05)
            f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), np.mean(psi_num, axis=0) / den)

        if use_tail_pi and score_kind == "hi2" and ctx["has_censoring"]:
            tau_cal, p_cal_tail = estimate_calibration_tail_prob(cal_cens, eta=eta)
            surv_hat = max(float(np.mean(A_ind)), 0.10)
            p_cond = min(p_cal_tail / surv_hat, 0.50)
            boundary = (D == 0) & (T >= max(tau_cal - 1e-9, float(t0) + 1.0))
            if p_cond > 1e-6 and np.any(boundary):
                tail_cdfs = []
                for k in np.where(boundary)[0]:
                    cyc, _, _, qh, _ = unit_rows[int(k)]
                    om = cyc > float(t0)
                    if np.any(om):
                        y_min = np.maximum(T[int(k)] - cyc[om], 0.0)
                        if rul_cap is not None:
                            y_min = np.minimum(y_min, float(rul_cap))
                        tail_cdfs.append(((y_min - qh[om])[:, None] <= grid[None, :]).mean(axis=0))
                if tail_cdfs:
                    f_det = np.mean(np.asarray(tail_cdfs, dtype=np.float64), axis=0)
                    f_use = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(
                        np.arange(Q), (1.0 - p_cond) * f_use + p_cond * f_det
                    )

        k_surv = max(int(np.sum(T > float(t0))), 4)
        target = (1.0 - float(alpha_tail)) if strict_theory else min((1.0 - alpha_tail) * (k_surv + 1.0) / k_surv, 0.995)
        idx = int(np.searchsorted(f_use, target, side="left"))
        if idx >= Q and strict_theory:
            return float("inf")
        return float(grid[min(idx, Q - 1)])

    return _fit_lm_tail("lo2", alpha / 2.0), _fit_lm_tail("hi2", alpha / 2.0), _fit_lm_tail("lo1", alpha)


def evaluate_maintenance_severity(
    test_units_true_ruls: List[np.ndarray],
    test_units_lower_bounds: List[np.ndarray],
    threshold_lambda: float,
    cost_preventive: float = 1.0,
    cost_failure: float = 10.0,
    lead_time: float = 10.0,
    downtime_preventive: float = 1.0,
    downtime_failure: float = 25.0,
) -> Dict[str, float]:
    """Evaluate continuous shortfall severity loss, binary & catastrophic failure, CR_100, Waste, and A_op."""
    base_res = evaluate_maintenance_fleet(
        test_units_true_ruls, test_units_lower_bounds, threshold_lambda,
        cost_preventive=cost_preventive, cost_failure=cost_failure, lead_time=lead_time,
        downtime_preventive=downtime_preventive, downtime_failure=downtime_failure,
    )
    sevs, cats = [], []
    for r, lb in zip(test_units_true_ruls, test_units_lower_bounds):
        sevs.append(compute_severity_shortfall_loss(r, lb, threshold_lambda, lead_time=lead_time))
        cats.append(1.0 if len(np.where(lb <= threshold_lambda)[0]) == 0 else 0.0)
    a_op = compute_operational_availability(
        base_res.mean_useful_cycles, base_res.failure_rate,
        downtime_preventive=downtime_preventive, downtime_failure=downtime_failure,
    )
    return {
        "lambda_hat": base_res.lambda_hat,
        "severity_loss": float(np.mean(sevs)),
        "failure_rate": base_res.failure_rate,
        "catastrophic_rate": float(np.mean(cats)),
        "cost_rate_100": base_res.cost_rate_100,
        "mean_wasted_rul": base_res.mean_wasted_rul,
        "op_availability": a_op,
        "actual_cycle1_rate": base_res.actual_cycle1_rate,
    }
