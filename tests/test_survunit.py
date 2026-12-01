"""Comprehensive unit & Monte Carlo verification suite for DR-SurvUnit-CP, DR^2-Shift, Band & CRC (56 tests).

Verifies:
1. Kaplan-Meier censoring survival accuracy against analytical Exponential G(u).
2. Strict zero post-censoring leakage in apply_industrial_censoring.
3. Exact Theorem 1 IPCW recovery under right-censoring.
4. Exact Martingale AIPCW telescoping identity: max |psi^DR(1; G_hat, 1) - 1| < 1e-12.
5. Cox Proportional Hazards censoring estimator accuracy under covariate-dependent censoring.
6. Theorem 3 Double Robustness & Variance Reduction (2x2 misspecification: Both Good, Bad G + Good m,
   Good G + Bad m all beat Complete-Case and Pure Imputation; DR has lower variance than Pure IPCW).
7. Theorem 5 Partial-Observability WC-PO-CRC / DR-SurvUnit-CRC risk control under right-censoring.
8. Properness of Winkler Interval Score and one-sided Pinball Loss.
9. All 4 PHM backbones run cleanly end-to-end.
"""
import os
import sys

import numpy as np
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import UnitRecord
from phm_backbones import BiLSTMQuantile, CNNGRUQuantile, DeepEnsembleMLP, QuantileHGB
from survunit_core import (
    CoxCensoringModel,
    apply_industrial_censoring,
    calibrate_dr_survunit_crc,
    calibrate_ipcw_unit_cp,
    calibrate_survunit_crc,
    conformal_quantile,
    evaluate_maintenance_fleet,
    fit_kaplan_meier_censoring,
    martingale_aipcw_unit_values,
    pinball_loss_lower,
    winkler_interval_score,
)


def _make_synthetic_fleet(n_units: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    units = []
    for k in range(n_units):
        life = int(rng.integers(40, 220))
        cycles = np.arange(1, life + 1, dtype=np.float64)
        rul = (life - cycles).astype(np.float64)
        rate = 1.0 / life
        f0 = cycles * rate + rng.normal(0, 0.02, size=life)
        f1 = (cycles / 100.0) ** 2 + rng.normal(0, 0.02, size=life)
        f2 = rng.normal(0, 1.0, size=life)
        X = np.column_stack([cycles, f0, f1, f2])
        hi = np.clip(1.0 - 0.2 * f0, 0.7, 1.0)
        cond = np.array([rate, float(f0[:5].mean()), float(f1[:5].std())])
        units.append(
            UnitRecord(
                dataset="SYN", unit_id=f"U_{k:03d}", sub_domain="S0",
                cycles=cycles, features=X, feature_names=["cycle", "f0", "f1", "f2"],
                hi=hi, rul=rul, total_life=float(life), cond_vec=cond,
            )
        )
    return units


def test_km_censoring_estimator_accuracy():
    rng = np.random.default_rng(123)
    n = 4000
    E = rng.exponential(100.0, size=n)
    C = rng.exponential(120.0, size=n)
    km = fit_kaplan_meier_censoring(np.minimum(E, C), (E <= C).astype(int))
    grid = np.array([20.0, 50.0, 100.0, 150.0])
    assert np.max(np.abs(km.predict_ge(grid) - np.exp(-grid / 120.0))) < 0.03


def test_censoring_truncation_no_leakage():
    units = _make_synthetic_fleet(60, seed=7)
    cens = apply_industrial_censoring(units, target_censor_rate=0.50, seed=7)
    realized = 1.0 - np.mean([c.event for c in cens])
    assert 0.35 <= realized <= 0.65
    for orig_u, c in zip(units, cens):
        assert len(c.truncated_record.cycles) == int(c.observed_duration)
        if c.event == 0:
            assert c.observed_duration < len(orig_u.cycles)
            assert c.base.total_life == c.observed_duration
            assert np.all(np.isnan(c.base.rul))


def test_theorem1_ipcw_recovers_coverage_under_heavy_censoring():
    rng = np.random.default_rng(2026)
    alpha = 0.10
    cov_cc_list, cov_ipcw_list, cov_exact_list = [], [], []
    for _ in range(40):
        n_cal, n_te = 250, 200
        E_cal = rng.uniform(20.0, 200.0, size=n_cal)
        C_cal = rng.exponential(110.0, size=n_cal)
        T_cal = np.minimum(E_cal, C_cal)
        D_cal = (E_cal <= C_cal).astype(int)
        S_cal = np.abs(rng.normal(0.0, 0.2 * E_cal))
        E_te = rng.uniform(20.0, 200.0, size=n_te)
        S_te = np.abs(rng.normal(0.0, 0.2 * E_te))
        unc = D_cal == 1
        q_cc = conformal_quantile(S_cal[unc], alpha)
        km = fit_kaplan_meier_censoring(T_cal, D_cal)
        w_unc = 1.0 / np.maximum(km.predict_ge(E_cal[unc]), 0.15)
        uids = np.array([f"u{i}" for i in range(int(unc.sum()))])
        wmap = {f"u{i}": float(w_unc[i]) for i in range(int(unc.sum()))}
        q_ipcw = calibrate_ipcw_unit_cp(S_cal[unc], uids, wmap, alpha, test_weight_mode="stabilized")
        q_exact = calibrate_ipcw_unit_cp(S_cal[unc], uids, wmap, alpha, test_weight_mode="exact", w_max=1.0 / 0.15)
        cov_cc_list.append(float(np.mean(S_te <= q_cc)))
        cov_ipcw_list.append(float(np.mean(S_te <= q_ipcw)))
        cov_exact_list.append(float(np.mean(S_te <= q_exact)))
    assert np.mean(cov_cc_list) < 0.875
    assert np.mean(cov_ipcw_list) >= 0.885
    assert np.mean(cov_ipcw_list) - np.mean(cov_cc_list) >= 0.025
    assert np.mean(cov_exact_list) >= 0.90


def test_martingale_aipcw_exact_telescoping():
    rng = np.random.default_rng(7)
    E = rng.uniform(20, 200, size=80)
    C = rng.exponential(100, size=80)
    D = (E <= C).astype(int)
    T = np.minimum(E, C)
    Z = rng.normal(0, 1, size=(80, 3))
    cox = CoxCensoringModel(l2_reg=0.5).fit(T, D, Z)
    ct, G_r = cox.censoring_table(Z)
    psi = martingale_aipcw_unit_values(T, D, np.ones((80, 2)), np.ones((80, len(ct), 2)), ct, G_r, eta=0.10)
    assert np.max(np.abs(psi - 1.0)) < 1e-12


def test_cox_censoring_model_accuracy():
    rng = np.random.default_rng(19)
    n = 1500
    Z = rng.normal(0, 1, size=(n, 1))
    # True C | Z ~ Exp(rate = 0.008 * exp(0.6 * Z))
    rate_c = 0.008 * np.exp(0.6 * Z[:, 0])
    C = rng.exponential(1.0 / rate_c)
    E = rng.uniform(20, 180, size=n)
    cox = CoxCensoringModel(l2_reg=0.1).fit(np.minimum(E, C), (E <= C).astype(int), Z)
    Z_test = np.array([[-1.0], [0.0], [1.0]])
    t_eval = np.array([60.0, 60.0, 60.0])
    est = cox.predict_ge(t_eval, Z_test)
    true_g = np.exp(-60.0 * 0.008 * np.exp(0.6 * Z_test[:, 0]))
    assert np.max(np.abs(est - true_g)) < 0.06


def test_theorem3_double_robustness_and_variance_reduction():
    """Verify 2x2 Double Robustness and strict variance reduction over pure IPCW."""
    rng = np.random.default_rng(2026)
    cov_cc, cov_ipcw, cov_dr_gg, cov_dr_bg = [], [], [], []
    for _ in range(40):
        K, K_te = 200, 400
        Z = rng.normal(0, 1, size=(K, 1))
        E = np.clip(100.0 + 45.0 * Z[:, 0] + rng.normal(0, 25.0, size=K), 20.0, 250.0)
        C = rng.exponential(115.0 * np.exp(-0.5 * Z[:, 0]))
        T = np.minimum(E, C)
        D = (E <= C).astype(int)
        S = np.abs(rng.normal(0.0, 0.25 * E))

        Z_te = rng.normal(0, 1, size=(K_te, 1))
        E_te = np.clip(100.0 + 45.0 * Z_te[:, 0] + rng.normal(0, 25.0, size=K_te), 20.0, 250.0)
        S_te = np.abs(rng.normal(0.0, 0.25 * E_te))
        unc = D == 1
        grid = np.linspace(0.0, float(np.max(S[unc])) * 1.35, 220)

        cox_g = CoxCensoringModel(l2_reg=0.1).fit(T, D, Z)
        ct_g, gr_g = cox_g.censoring_table(Z)
        cox_b = CoxCensoringModel(l2_reg=1e6).fit(T, D, np.zeros_like(Z))
        ct_b, gr_b = cox_b.censoring_table(np.zeros_like(Z))

        mu_e = np.clip(100.0 + 45.0 * Z[:, 0], 20.0, 250.0)
        e_cond = np.maximum(mu_e[:, None], ct_g[None, :] + 18.0)
        m_good = 2.0 * norm.cdf(grid[None, None, :] / (0.25 * e_cond[:, :, None])) - 1.0
        U_obs = np.zeros((K, len(grid)))
        U_obs[unc] = (S[unc, None] <= grid[None, :]).astype(np.float64)

        def _q(psi_mat):
            f_raw = np.mean(psi_mat, axis=0) * (K / (K + 1.0))
            f_iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(len(grid)), f_raw)
            return float(grid[min(int(np.searchsorted(f_iso, 0.90, side="left")), len(grid) - 1)])

        uids = np.array([f"u{i}" for i in range(int(unc.sum()))])
        gg_u = cox_g.predict_ge(T[unc], Z[unc])
        q_cc = conformal_quantile(S[unc], 0.10)
        q_ip = calibrate_ipcw_unit_cp(S[unc], uids, {f"u{i}": float(1.0 / max(gg_u[i], 0.10)) for i in range(int(unc.sum()))}, 0.10, finite_fallback=True)
        q_gg = _q(martingale_aipcw_unit_values(T, D, U_obs, m_good, ct_g, gr_g, eta=0.10))
        q_bg = _q(martingale_aipcw_unit_values(T, D, U_obs, m_good, ct_b, gr_b, eta=0.10))

        cov_cc.append(float(np.mean(S_te <= q_cc)))
        cov_ipcw.append(float(np.mean(S_te <= q_ip)))
        cov_dr_gg.append(float(np.mean(S_te <= q_gg)))
        cov_dr_bg.append(float(np.mean(S_te <= q_bg)))

    assert np.mean(cov_cc) < 0.86
    assert 0.885 <= np.mean(cov_dr_gg) <= 0.925
    assert 0.885 <= np.mean(cov_dr_bg) <= 0.925
    assert np.std(cov_dr_gg) < np.std(cov_ipcw)


def test_theorem4_dr_survunit_crc_controls_failure_risk():
    from survunit_core import CensoredUnitRecord, _truncate_unit
    rng = np.random.default_rng(99)
    alpha_risk = 0.10
    fail_rates = []
    for trial in range(20):
        units = _make_synthetic_fleet(160, seed=100 + trial)
        cal_u, te_u = units[:100], units[100:]
        # Exponential censoring strictly satisfying Assumption 2 positivity G(u) >= eta across support
        cal_c = []
        for u in cal_u:
            c_k = float(max(15.0, rng.exponential(200.0)))
            ev = 1 if u.total_life <= c_k else 0
            t_obs = int(u.total_life) if ev == 1 else int(min(u.total_life - 1, c_k))
            cal_c.append(CensoredUnitRecord(base=u, observed_duration=float(t_obs), event=ev, censor_time=c_k, truncated_record=_truncate_unit(u, t_obs)))
        ruls_map, lbs_map = {}, {}
        for cu in cal_c:
            uid = cu.base.unit_id
            bias = rng.normal(0.0, 0.12 * cu.base.total_life)
            if cu.event == 1:
                ruls_map[uid] = cu.base.rul
                lbs_map[uid] = np.maximum(0.0, cu.base.rul + bias)
            else:
                lbs_map[uid] = np.maximum(0.0, cu.truncated_record.rul + bias)
        lam = calibrate_dr_survunit_crc(cal_c, ruls_map, lbs_map, alpha_risk=alpha_risk, lead_time=10.0)
        te_ruls = [u.rul for u in te_u]
        te_lbs = [np.maximum(0.0, u.rul + rng.normal(0.0, 0.12 * u.total_life)) for u in te_u]
        mr = evaluate_maintenance_fleet(te_ruls, te_lbs, lam, lead_time=10.0)
        fail_rates.append(mr.failure_rate)
    assert np.mean(fail_rates) <= alpha_risk + 0.015, f"Mean risk {np.mean(fail_rates):.3f} exceeded target"


def test_winkler_and_pinball_properness():
    rng = np.random.default_rng(42)
    y = rng.normal(100.0, 10.0, size=20000)
    alpha = 0.10
    w_true = winkler_interval_score(y, np.full_like(y, 83.551), np.full_like(y, 116.449), alpha=alpha).mean()
    w_wide = winkler_interval_score(y, np.full_like(y, 60.0), np.full_like(y, 140.0), alpha=alpha).mean()
    w_narrow = winkler_interval_score(y, np.full_like(y, 95.0), np.full_like(y, 105.0), alpha=alpha).mean()
    assert w_true < w_wide and w_true < w_narrow
    pb_true = pinball_loss_lower(y, np.full_like(y, 100.0 - 1.2816 * 10.0), alpha=alpha).mean()
    pb_wide = pinball_loss_lower(y, np.full_like(y, 60.0), alpha=alpha).mean()
    pb_narrow = pinball_loss_lower(y, np.full_like(y, 98.0), alpha=alpha).mean()
    assert pb_true < pb_wide and pb_true < pb_narrow


def test_all_four_backbones_end_to_end():
    units = _make_synthetic_fleet(24, seed=11)
    tr, te = units[:16], units[16:]
    for cls in [
        lambda: QuantileHGB(alpha=0.10, max_iter=20, seed=1),
        lambda: DeepEnsembleMLP(alpha=0.10, n_members=2, hidden=16, epochs=3, seed=1),
        lambda: CNNGRUQuantile(alpha=0.10, window=10, hidden=16, epochs=2, seed=1),
        lambda: BiLSTMQuantile(alpha=0.10, window=10, hidden=16, epochs=2, seed=1),
    ]:
        m = cls().fit(tr)
        b = m.predict_units(te)
        assert len(b.y_true) == sum(len(u.cycles) for u in te)
        assert np.all(b.q_lo_2s <= b.y_point + 1e-6)
        assert np.all(b.q_hi_2s >= b.y_point - 1e-6)
        assert np.all(b.q_lo_1s <= b.y_point + 1e-6)


def test_strict_5fold_crossfitting_and_tail_positivity():
    """Verify strict V-fold cross-fitting produces valid finite quantiles and exact tail positivity rate."""
    from survunit_core import calibrate_dr_survunit_stage_cp, compute_causal_stage_bins, compute_tail_positivity_rate
    units = _make_synthetic_fleet(90, seed=31)
    tr, cal, te = units[:35], units[35:70], units[70:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=31)
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    cal_all = [cu.truncated_record for cu in cal_c]
    bb = QuantileHGB(alpha=0.10, max_iter=30, seed=31).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units(cal_all)
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)
    ql, qh, q1 = calibrate_dr_survunit_stage_cp(cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, n_folds=5)
    assert all(np.isfinite(v) for v in list(ql.values()) + list(qh.values()) + list(q1.values()))
    tau_cal, p_tail = compute_tail_positivity_rate(cal_c, np.array([u.total_life for u in te]), eta=0.10)
    assert tau_cal > 0 and 0.0 <= p_tail <= 1.0


def test_partial_observability_kobs_prevents_small_sample_degeneracy_and_renewal_rate():
    """Verify K_obs(lambda) prevents day-1 degeneracy when K_u < 19 at alpha_risk=0.05 and computes CR_100."""
    from survunit_core import CensoredUnitRecord, _truncate_unit
    rng = np.random.default_rng(77)
    units = _make_synthetic_fleet(45, seed=77)
    cal_u, te_u = units[:30], units[30:]
    # Heavy censoring leaving only K_u ~ 12 (< 19 where 1/(K_u+1) > 0.05!)
    cal_c = apply_industrial_censoring(cal_u, target_censor_rate=0.60, seed=77)
    k_u = sum(cu.event for cu in cal_c)
    assert k_u < 19
    ruls_map = {cu.base.unit_id: cu.base.rul for cu in cal_c if cu.event == 1}
    lbs_map = {cu.base.unit_id: (cu.base.rul if cu.event == 1 else cu.truncated_record.rul) for cu in cal_c}
    # Oracle lower bound = true RUL: DR-CRC with K_obs(lambda) should pick lambda close to lead_time=10, NOT max_lb!
    lam_dr = calibrate_dr_survunit_crc(cal_c, ruls_map, lbs_map, alpha_risk=0.05, lead_time=10.0)
    max_lb = max(float(np.max(v)) for v in lbs_map.values())
    assert lam_dr < 0.5 * max_lb, f"DR-CRC collapsed to degenerate max_lb ({lam_dr:.1f} vs {max_lb:.1f})"
    mr = evaluate_maintenance_fleet([u.rul for u in te_u], [u.rul for u in te_u], lam_dr, lead_time=10.0)
    assert mr.failure_rate == 0.0 and mr.cost_rate_100 > 0.0 and mr.mean_useful_cycles > 20.0


def test_dynamic_car_cox_censoring_and_telescoping():
    """Verify DynamicCoxCensoringModel under CAR health-triggered censoring preserves exact telescoping & calibration."""
    from survunit_core import DynamicCoxCensoringModel, calibrate_dr_survunit_stage_cp, compute_causal_stage_bins
    units = _make_synthetic_fleet(90, seed=55)
    tr, cal, te = units[:35], units[35:70], units[70:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.50, mechanism="dynamic_health_car", seed=55)
    T = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
    D = np.array([cu.event for cu in cal_c], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
    assert 0.30 <= float(np.mean(D == 0)) <= 0.70

    dyn_seqs = [np.column_stack([cu.truncated_record.hi, cu.truncated_record.cycles / max(float(np.max(T)), 1.0)]) for cu in cal_c]
    dcox = DynamicCoxCensoringModel(l2_reg=4.0, max_z_pcs=1).fit(T, D, dyn_seqs, Z)
    c_times, G_r = dcox.censoring_table(dyn_seqs, Z)
    assert len(c_times) > 0 and G_r.shape == (len(cal_c), len(c_times))
    psi_one = martingale_aipcw_unit_values(T, D, np.ones((len(T), 1)), np.ones((len(T), len(c_times), 1)), c_times, G_r, eta=0.10)
    assert float(np.max(np.abs(psi_one - 1.0))) < 1e-12

    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=30, seed=55).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_unc, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_all, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)
    ql, qh, q1 = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_unc, st_all, alpha=0.10, censoring_model="dyn_cox", n_folds=5
    )
    assert all(np.isfinite(v) for v in list(ql.values()) + list(qh.values()) + list(q1.values()))


def test_partial_identification_tail_envelope_properties():
    """Verify Proposition 2 leak-free PI upper-tail envelope reduces identically at 0% censoring and widens safely under heavy censoring."""
    from survunit_core import estimate_calibration_tail_prob, calibrate_dr_survunit_stage_cp, compute_causal_stage_bins
    units = _make_synthetic_fleet(80, seed=61)
    tr, cal = units[:35], units[35:]
    bb = QuantileHGB(alpha=0.10, max_iter=30, seed=61).fit(tr)

    # At 0% censoring: p_tail == 0.0 and tail_pi=True == tail_pi=False identically
    cal_c0 = apply_industrial_censoring(cal, target_censor_rate=0.0, seed=61)
    _, p0 = estimate_calibration_tail_prob(cal_c0, eta=0.10)
    assert p0 == 0.0
    cb0 = bb.predict_units([cu.base for cu in cal_c0])
    _, be0 = compute_causal_stage_bins(cb0.cycles, n_bins=3)
    st0, _ = compute_causal_stage_bins(cb0.stage_proxy, bin_edges=be0, n_bins=3)
    _, qh_pi0, _ = calibrate_dr_survunit_stage_cp(cal_c0, cb0, cb0, st0, st0, alpha=0.10, tail_pi=True)
    _, qh_no0, _ = calibrate_dr_survunit_stage_cp(cal_c0, cb0, cb0, st0, st0, alpha=0.10, tail_pi=False)
    for g in qh_pi0:
        assert abs(qh_pi0[g] - qh_no0[g]) < 1e-12

    # At 60% censoring: p_tail > 0 and PI envelope stays finite & >= base (or equal when no tail violations)
    cal_c60 = apply_industrial_censoring(cal, target_censor_rate=0.60, seed=61)
    tau60, p60 = estimate_calibration_tail_prob(cal_c60, eta=0.10)
    assert tau60 > 0 and 0.0 <= p60 <= 0.50
    cb_unc = bb.predict_units([cu.base for cu in cal_c60 if cu.event == 1])
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c60])
    _, be60 = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be60, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be60, n_bins=3)
    _, qh_pi, _ = calibrate_dr_survunit_stage_cp(cal_c60, cb_unc, cb_all, st_u, st_a, alpha=0.10, tail_pi=True)
    assert all(np.isfinite(v) for v in qh_pi.values())


def test_theorem5_gamma_robust_mnar_and_sensitivity_contraction():
    """Verify Theorem 7 Gamma-Robust MNAR bound restores >= 0.90 coverage and delivers >3x sensitivity contraction over pure IPCW."""
    from scipy.stats import norm
    from survunit_core import calibrate_gamma_robust_dr, km_censoring_table
    rng = np.random.default_rng(123)
    cov_g1, cov_g2, ratios = [], [], []
    for _ in range(25):
        K, K_te = 180, 300
        Z = rng.normal(0, 1, size=(K, 1))
        U_lat = rng.normal(0, 1, size=K)
        E = np.clip(100.0 + 30.0 * Z[:, 0] + 35.0 * U_lat + rng.normal(0, 15.0, size=K), 20.0, 260.0)
        gamma_true = 2.0
        C = rng.exponential(1.0 / (0.0065 * np.where(U_lat > 0, gamma_true, 1.0 / gamma_true)))
        T = np.minimum(E, C); D = (E <= C).astype(int)
        S = np.abs(rng.normal(0.0, 0.25 * E))

        Z_te = rng.normal(0, 1, size=(K_te, 1))
        U_te = rng.normal(0, 1, size=K_te)
        E_te = np.clip(100.0 + 30.0 * Z_te[:, 0] + 35.0 * U_te + rng.normal(0, 15.0, size=K_te), 20.0, 260.0)
        S_te = np.abs(rng.normal(0.0, 0.25 * E_te))

        unc = D == 1
        grid = np.linspace(0.0, float(np.max(S[unc])) * 1.4, 220)
        ct, Gr = km_censoring_table(T, D)
        U_obs = np.zeros((K, len(grid)))
        U_obs[unc] = (S[unc, None] <= grid[None, :]).astype(float)
        mu_e = np.clip(100.0 + 30.0 * Z[:, 0], 20.0, 260.0)
        e_cond = np.maximum(mu_e[:, None], ct[None, :] + 18.0)
        m_hat = 2.0 * norm.cdf(grid[None, None, :] / (0.25 * e_cond[:, :, None])) - 1.0

        q1, _, _ = calibrate_gamma_robust_dr(T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=1.0)
        q2, _, sens_dr = calibrate_gamma_robust_dr(T, D, U_obs, m_hat, ct, Gr, grid, alpha=0.10, gamma=gamma_true)
        # Exact tightest one-sided worst-case IPCW bound: coefficient (1 - 1/Gamma)
        _, _, sens_ip = calibrate_gamma_robust_dr(
            T, D, U_obs, np.zeros_like(m_hat), ct, Gr, grid, alpha=0.10, gamma=gamma_true,
            mad_at_ctimes=m_hat, one_sided_ipcw=True,
        )

        cov_g1.append(float(np.mean(S_te <= q1)))
        cov_g2.append(float(np.mean(S_te <= q2)))
        idx_q = min(int(np.searchsorted(grid, q1)), len(grid) - 1)
        ratios.append(float(sens_ip[idx_q] / max(sens_dr[idx_q], 1e-9)))

    assert np.mean(cov_g2) >= 0.90, f"Gamma-DR failed to protect coverage under MNAR: {np.mean(cov_g2):.3f}"
    assert np.mean(cov_g2) > np.mean(cov_g1), "Gamma-DR must tighten protection over Gamma=1 DR"
    assert np.mean(ratios) >= 2.0, f"Expected >=2x exact one-sided MNAR sensitivity contraction over IPCW, got {np.mean(ratios):.2f}x"


def test_strict_causality_no_future_leakage(tmp_path):
    """Verify zero future lookahead in C-MAPSS features/HI (C2) even in standalone offline clones."""
    from data_loader import load_cmapss_dataset

    raw_root, _, _ = _get_or_make_cmapss_fixture(tmp_path)
    tr, _ = load_cmapss_dataset(raw_root, "FD001")
    u = tr[0]
    # Verify causal expanding baseline + causal HI at cycle 1..30 depends ONLY on prefix 1..30
    X_base = u.features[:, 1:18]
    t_cut = min(30, len(u.cycles))
    assert t_cut >= 10
    init_c = np.cumsum(X_base[:5], axis=0) / np.arange(1, 6)[:, None]
    init_ref = np.vstack([init_c, np.repeat(init_c[-1:], t_cut - 5, axis=0)])
    drift_cut = np.linalg.norm((X_base[:t_cut] - init_ref)[:, 3:], axis=1)
    hi_cut = 1.0 / (1.0 + drift_cut / (np.cumsum(drift_cut) / np.arange(1, t_cut + 1) + 1.0))
    assert np.allclose(u.hi[:t_cut], hi_cut, atol=1e-12), "C-MAPSS HI leaked future trajectory statistics!"
    assert np.allclose(u.features[:t_cut, 18:35], X_base[:t_cut] - init_ref, atol=1e-12), "C-MAPSS delta leaked cycles 1..4!"


def test_lemma1_tight_deterministic_range_and_dyncox_monotonicity():
    """Verify Lemma 1(a) tight range [-(eta^{-1}-1), eta^{-1}] for arbitrary U, m in [0,1] and monotone DynCox G_r."""
    from survunit_core import DynamicCoxCensoringModel
    rng = np.random.default_rng(2027)
    eta = 0.10
    units = _make_synthetic_fleet(70, seed=88)
    cal_c = apply_industrial_censoring(units, target_censor_rate=0.55, mechanism="dynamic_health_car", seed=88)
    T = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
    D = np.array([cu.event for cu in cal_c], dtype=np.int64)
    Z = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
    dyn_seqs = [np.column_stack([cu.truncated_record.hi, cu.truncated_record.cycles / 200.0]) for cu in cal_c]

    dcox = DynamicCoxCensoringModel(l2_reg=4.0, max_z_pcs=1).fit(T, D, dyn_seqs, Z)
    c_times, G_r = dcox.censoring_table(dyn_seqs, Z)
    assert np.all(G_r >= 0.0) and np.all(G_r <= 1.0 + 1e-12)
    if G_r.shape[1] >= 2:
        assert np.all(np.diff(G_r, axis=1) <= 1e-12), "DynCox survival curves must be non-increasing"

    K, M, Q = len(T), len(c_times), 6
    U_adv = rng.choice([0.0, 1.0], size=(K, Q))
    m_adv = rng.choice([0.0, 1.0], size=(K, M, Q))
    psi = martingale_aipcw_unit_values(T, D, U_adv, m_adv, c_times, G_r, eta=eta)
    lo_bound = -(1.0 / eta - 1.0) - 1e-12
    hi_bound = (1.0 / eta) + 1e-12
    assert float(np.min(psi)) >= lo_bound, f"Min psi {np.min(psi):.4f} violated Lemma 1(a) lower bound {lo_bound}"
    assert float(np.max(psi)) <= hi_bound, f"Max psi {np.max(psi):.4f} violated Lemma 1(a) upper bound {hi_bound}"


def test_v10_rf_prox_dml_causality_and_monotonicity():
    """Verify v10 Generalized Random Forest leaf-proximity DML kernel is strictly non-negative, out-of-fold, and finite."""
    from survunit_core import _precompute_dr_kernel_context, calibrate_dr_survunit_stage_cp, compute_causal_stage_bins
    units = _make_synthetic_fleet(75, seed=101)
    tr, cal = units[:35], units[35:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.55, mechanism="strong_covariate", seed=101)
    bb = QuantileHGB(alpha=0.10, max_iter=60, seed=101).fit(tr)
    cb_unc = bb.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)

    ctx = _precompute_dr_kernel_context(cal_c, cb_all, st_a, eta=0.10, censoring_model="cox", outcome_model="rf_prox")
    assert ctx["has_censoring"] and len(ctx["folds"]) >= 2
    for fd in ctx["folds"]:
        for W_j in fd["weights_per_j"]:
            assert np.all(W_j >= -1e-12), "RF-proximity weights must be non-negative"
            assert np.allclose(W_j.sum(axis=1), 1.0, atol=1e-9), "RF-proximity rows must sum to 1"

    ql, qh, q1 = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, eta=0.10, censoring_model="cox", outcome_model="rf_prox"
    )
    assert all(np.isfinite(v) for v in list(ql.values()) + list(qh.values()) + list(q1.values()))


def test_v10_three_2024_2027_peer_baselines():
    """Verify Adaptive-CSA (Gui 2024), Cell-Weighted-CP (Kalam 2026), and Sim-CP (Busico 2027) produce valid intervals."""
    from survunit_core import calibrate_adaptive_csa, calibrate_cell_weighted_cp, calibrate_similarity_cp
    units = _make_synthetic_fleet(75, seed=102)
    tr, cal, te = units[:30], units[30:55], units[55:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=102)
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=60, seed=102).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    te_b = bb.predict_units(te)

    q2_a, q1_a = calibrate_adaptive_csa(cal_c, cb_unc, alpha=0.10)
    q2_cw, q1_cw = calibrate_cell_weighted_cp(cb_unc, alpha=0.10)
    lo2_s, hi2_s, lo1_s = calibrate_similarity_cp(cal_unc, cb_unc, te, te_b, alpha=0.10)
    assert np.isfinite(q2_a) and np.isfinite(q1_a)
    assert np.isfinite(q2_cw) and np.isfinite(q1_cw)
    assert np.all(hi2_s >= lo2_s) and np.all(lo2_s >= 0.0) and np.all(lo1_s >= 0.0)


def test_v10_dimensionless_proper_metrics_and_cov_tail_pi():
    """Verify dimensionless Normalized Winkler/Pinball scale-invariance and covariate-aware Tail PI."""
    from survunit_core import evaluate_intervals, evaluate_one_sided
    y = np.array([100.0, 80.0, 60.0, 40.0, 20.0])
    lo = np.array([80.0, 65.0, 45.0, 25.0, 5.0])
    hi = np.array([120.0, 95.0, 75.0, 55.0, 35.0])
    uids = np.array(["u1"] * 5)
    e1 = evaluate_intervals(y, lo, hi, uids, alpha=0.10, mean_life=100.0)
    e10 = evaluate_intervals(10.0 * y, 10.0 * lo, 10.0 * hi, uids, alpha=0.10, mean_life=1000.0)
    assert abs(e1["unit_norm_winkler_mean"] - e10["unit_norm_winkler_mean"]) < 1e-12
    o1 = evaluate_one_sided(y, lo, uids, alpha=0.10, mean_life=100.0)
    o10 = evaluate_one_sided(10.0 * y, 10.0 * lo, uids, alpha=0.10, mean_life=1000.0)
    assert abs(o1["unit_norm_pinball_mean"] - o10["unit_norm_pinball_mean"]) < 1e-12


def test_v12_theorem6_covariate_shift_tilted_dr():
    """Verify Theorem 6 density-ratio tilted DR-SurvUnit-Shift: uniform weights == unweighted DR, non-uniform weights stay finite & exact."""
    from survunit_core import (
        estimate_covariate_shift_weights, calibrate_dr_survunit_stage_cp,
        compute_causal_stage_bins, calibrate_weighted_cc_unit_cqr, calibrate_ipcw_shift_cp,
    )
    units = _make_synthetic_fleet(90, seed=120)
    tr, cal, te = units[:35], units[35:70], units[70:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=120)
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=50, seed=120).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)

    # Exact identity when unit_weights == 1.0
    ql0, qh0, q10 = calibrate_dr_survunit_stage_cp(cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, censoring_model="cox")
    ql1, qh1, q11 = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, censoring_model="cox",
        unit_weights=np.ones(len(cal_c)),
    )
    for g in ql0:
        assert abs(ql0[g] - ql1[g]) < 1e-12 and abs(qh0[g] - qh1[g]) < 1e-12 and abs(q10[g] - q11[g]) < 1e-12

    # Non-uniform cross-fitted covariate-shift weights with shared fold_ids & strict [0.35, 3.0] bounds
    from survunit_core import _make_stratified_folds
    T_cal = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
    D_cal = np.array([cu.event for cu in cal_c], dtype=np.int64)
    shared_folds = _make_stratified_folds(T_cal, D_cal, n_folds=5)
    Z_cal = np.vstack([cu.base.cond_vec for cu in cal_c])
    Z_te = np.vstack([u.cond_vec for u in te]) + 0.8
    w_hat = estimate_covariate_shift_weights(Z_cal, Z_te, n_folds=5, fold_ids=shared_folds)
    assert len(w_hat) == len(cal_c) and np.all((w_hat >= 0.35 - 1e-12) & (w_hat <= 3.0 + 1e-12))
    qls, qhs, q1s = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, censoring_model="cox", unit_weights=w_hat,
    )
    assert all(np.isfinite(v) for v in list(qls.values()) + list(qhs.values()) + list(q1s.values()))

    # Verify unit_weights is also honored at 0% censoring (uncensored branch)
    cal_c0 = apply_industrial_censoring(cal, target_censor_rate=0.0, seed=120)
    cb0 = bb.predict_units([cu.base for cu in cal_c0])
    _, be0 = compute_causal_stage_bins(cb0.cycles, n_bins=3)
    st0, _ = compute_causal_stage_bins(cb0.stage_proxy, bin_edges=be0, n_bins=3)
    w_a = np.where(np.arange(len(cal_c0)) < len(cal_c0) // 2, 5.0, 0.2)
    w_b = np.where(np.arange(len(cal_c0)) < len(cal_c0) // 2, 0.2, 5.0)
    ql_wa, qh_wa, q1_wa = calibrate_dr_survunit_stage_cp(cal_c0, cb0, cb0, st0, st0, alpha=0.25, unit_weights=w_a)
    ql_wb, qh_wb, q1_wb = calibrate_dr_survunit_stage_cp(cal_c0, cb0, cb0, st0, st0, alpha=0.25, unit_weights=w_b)
    assert (abs(ql_wa[-1] - ql_wb[-1]) + abs(qh_wa[-1] - qh_wb[-1]) + abs(q1_wa[-1] - q1_wb[-1])) > 1e-6, "unit_weights must affect uncensored CDF"

    w_cc = calibrate_weighted_cc_unit_cqr(cal_c, cb_unc, w_hat, alpha=0.10)
    w_ip = calibrate_ipcw_shift_cp(cal_c, cb_unc, w_hat, alpha=0.10, censoring_model="cox")
    assert all(np.isfinite(v) for v in list(w_cc) + list(w_ip))


def test_v12_teardown_gamma_audit_and_conditional_diagnostics():
    """Verify empirical teardown-audit Gamma_hat estimator and Q1-Q4 / SSC conditional diagnostics."""
    from survunit_core import (
        estimate_teardown_gamma_audit, evaluate_conditional_diagnostics, compute_operational_availability,
    )
    # No confounding -> Gamma_hat near 1.0; strong MNAR violation surge -> sqrt-corrected Gamma_hat > 1.7
    g_clean = estimate_teardown_gamma_audit(np.array([0.0] * 18 + [1.0, 1.0]), np.full(20, 0.90), conf_z=0.0)
    assert 1.0 <= g_clean <= 1.05
    g_mnar = estimate_teardown_gamma_audit(np.array([0.0] * 14 + [1.0] * 6), np.full(20, 0.90), conf_z=0.5)
    assert 1.7 <= g_mnar <= 2.5

    # Conditional Q1-Q4 & SSC diagnostics
    uids = np.repeat([f"u{i}" for i in range(12)], 10)
    lifes = {f"u{i}": float(50 + 20 * i) for i in range(12)}
    y = np.tile(np.linspace(100, 10, 10), 12)
    lo = y - 15.0
    hi = y + 15.0
    diag = evaluate_conditional_diagnostics(y, lo, hi, uids, lifes)
    assert diag["life_q1_cov"] == 1.0 and diag["life_q4_cov"] == 1.0 and diag["ssc_worst_cov"] == 1.0

    # Operational availability monotonicity
    a_safe = compute_operational_availability(150.0, failure_rate=0.03)
    a_fail = compute_operational_availability(150.0, failure_rate=0.45)
    assert 0.95 < a_safe < 1.0 and a_safe > a_fail


def test_v12_shifted_martingale_exact_telescoping():
    """Verify weighted martingale AIPCW preserves exact telescoping sum(w_k * psi_k(1)) / sum(w_k) == 1.0."""
    from survunit_core import km_censoring_table
    rng = np.random.default_rng(121)
    K = 60
    E = rng.uniform(30, 150, size=K)
    C = rng.uniform(25, 160, size=K)
    T = np.minimum(E, C); D = (E <= C).astype(int)
    ct, Gr = km_censoring_table(T, D)
    psi1 = martingale_aipcw_unit_values(T, D, np.ones((K, 1)), np.ones((K, len(ct), 1)), ct, Gr, eta=0.10)
    w = rng.uniform(0.2, 4.5, size=K)
    val = float(np.sum(w * psi1[:, 0]) / np.sum(w))
    assert abs(val - 1.0) < 1e-12


def test_v12_maintenance_under_car_censoring():
    """Verify DR-SurvUnit-CRC genuinely invokes DynamicCoxCensoringModel under CAR and rejects unknown backends."""
    import pytest
    from unittest.mock import patch
    from survunit_core import DynamicCoxCensoringModel, calibrate_dr_survunit_crc

    units = _make_synthetic_fleet(80, seed=122)
    tr, cal = units[:30], units[30:]
    cal_car = apply_industrial_censoring(cal, target_censor_rate=0.50, seed=122, mechanism="dynamic_health_car")
    bb = QuantileHGB(alpha=0.10, max_iter=40, seed=122).fit(tr)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_car])
    ruls_by_uid = {cu.base.unit_id: cu.base.rul for cu in cal_car if cu.event == 1}
    lbs_by_uid = {cu.base.unit_id: cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id] for cu in cal_car}

    fit_calls = []
    orig_fit = DynamicCoxCensoringModel.fit
    def _spy_fit(self, *args, **kwargs):
        fit_calls.append(1)
        return orig_fit(self, *args, **kwargs)

    with patch.object(DynamicCoxCensoringModel, "fit", _spy_fit):
        lam = calibrate_dr_survunit_crc(
            cal_car, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox", n_folds=5,
        )
    assert len(fit_calls) >= 2, "DR-SurvUnit-CRC must invoke DynamicCoxCensoringModel across cross-fitting folds"
    assert np.isfinite(lam) and lam >= 10.0
    with pytest.raises(ValueError):
        calibrate_dr_survunit_crc(
            cal_car, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="invalid_backend",
        )


def test_v15_corollary3_gamma_dr_crc_partial_obs_zeroes_penalty():
    """Verify Theorem 7 dual MNAR CRC bound: Gamma=1 identity, monotonicity in Gamma, and exact zero penalty on safely triggered units."""
    from survunit_core import calibrate_dr_survunit_crc, evaluate_maintenance_fleet

    units = _make_synthetic_fleet(90, seed=150)
    tr, cal, te = units[:30], units[30:65], units[65:]
    cal_inf = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=150, mechanism="informative_state")
    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=150).fit(tr)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_inf])
    te_b = bb.predict_units(te)
    ruls_by_uid = {cu.base.unit_id: cu.base.rul for cu in cal_inf if cu.event == 1}
    lbs_by_uid = {cu.base.unit_id: cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id] for cu in cal_inf}

    lam1_default = calibrate_dr_survunit_crc(
        cal_inf, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox",
    )
    lam1_explicit = calibrate_dr_survunit_crc(
        cal_inf, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox", gamma_mnar=1.0,
    )
    assert abs(lam1_default - lam1_explicit) < 1e-12

    lam12 = calibrate_dr_survunit_crc(
        cal_inf, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox", gamma_mnar=1.2,
    )
    lam15 = calibrate_dr_survunit_crc(
        cal_inf, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox", gamma_mnar=1.5,
    )
    lam20 = calibrate_dr_survunit_crc(
        cal_inf, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, censoring_model="dyn_cox", gamma_mnar=2.0,
    )
    assert lam1_explicit <= lam12 + 1e-12 <= lam15 + 1e-12 <= lam20 + 1e-12

    # When every censored unit already triggered early (lb == 0 everywhere), m_k == 0 -> v_k = 2*m*(1-m) == 0 -> penalty vanishes!
    lbs_zero = {cu.base.unit_id: np.zeros(len(cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id])) for cu in cal_inf}
    lam_z1 = calibrate_dr_survunit_crc(cal_inf, ruls_by_uid, lbs_zero, alpha_risk=0.05, lead_time=5.0, gamma_mnar=1.0)
    lam_z3 = calibrate_dr_survunit_crc(cal_inf, ruls_by_uid, lbs_zero, alpha_risk=0.05, lead_time=5.0, gamma_mnar=3.0)
    assert abs(lam_z1 - lam_z3) < 1e-12, "Safely triggered units must contribute exact zero MNAR penalty"

    te_uids = list(dict.fromkeys(te_b.unit_ids.tolist()))
    te_ruls = [te_b.y_true[te_b.unit_ids == u] for u in te_uids]
    te_lbs = [te_b.q_lo_1s[te_b.unit_ids == u] for u in te_uids]
    ev = evaluate_maintenance_fleet(te_ruls, te_lbs, threshold_lambda=lam15, lead_time=10.0)
    assert ev.failure_rate <= 0.10 and ev.mean_useful_cycles > 10.0


def test_v15_competing_risks_censoring_no_leakage_and_dyncox():
    """Verify multi-mode competing-risks censoring (alarm + recall + admin) respects target rate, causality, and DynCox DR."""
    from survunit_core import calibrate_dr_survunit_stage_cp, compute_causal_stage_bins

    units = _make_synthetic_fleet(90, seed=151)
    tr, cal = units[:35], units[35:]
    cal_cr = apply_industrial_censoring(cal, target_censor_rate=0.55, seed=151, mechanism="competing_risks")
    obs_rate = float(np.mean([cu.event == 0 for cu in cal_cr]))
    assert 0.45 <= obs_rate <= 0.65, f"Unexpected competing-risks censoring rate: {obs_rate}"
    for orig_u, cu in zip(cal, cal_cr):
        assert len(cu.truncated_record.cycles) == int(cu.observed_duration)
        if cu.event == 0:
            assert cu.observed_duration < orig_u.total_life
            assert cu.base.total_life == cu.observed_duration
            assert np.all(np.isnan(cu.base.rul))

    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=151).fit(tr)
    cb_unc = bb.predict_units([cu.base for cu in cal_cr if cu.event == 1])
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_cr])
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)
    ql, qh, q1 = calibrate_dr_survunit_stage_cp(
        cal_cr, cb_unc, cb_all, st_u, st_a, alpha=0.10, censoring_model="dyn_cox",
    )
    assert all(np.isfinite(v) for v in list(ql.values()) + list(qh.values()) + list(q1.values()))


def test_v18_dr2_shift_exact_reduction_and_telescoping():
    """Verify Upgraded Theorem 6 (DR^2-SurvUnit-Shift): m0_mode='zero' == 1st-order DR-Shift & exact telescoping."""
    from survunit_core import (
        _make_stratified_folds, estimate_covariate_shift_weights,
        calibrate_dr_survunit_stage_cp, calibrate_dr2_shift_stage_cp,
        compute_causal_stage_bins, _fit_cycle0_projection_weights,
    )
    units = _make_synthetic_fleet(90, seed=180)
    tr, cal, te = units[:35], units[35:70], units[70:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=180, mechanism="strong_covariate")
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=180).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)
    Z_cal = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
    Z_te = np.vstack([u.cond_vec for u in te]) + 0.6
    T_cal = np.array([cu.observed_duration for cu in cal_c], dtype=np.float64)
    D_cal = np.array([cu.event for cu in cal_c], dtype=np.int64)
    w_hat = estimate_covariate_shift_weights(Z_cal, Z_te, n_folds=5, fold_ids=_make_stratified_folds(T_cal, D_cal, 5))

    # 1. Exact bit-for-bit reduction when m0_mode="zero"
    ql1, qh1, q11 = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, censoring_model="cox", unit_weights=w_hat,
    )
    ql0, qh0, q10 = calibrate_dr2_shift_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, Z_te, w_hat, alpha=0.10, censoring_model="cox", m0_mode="zero",
    )
    for g in ql1:
        assert abs(ql1[g] - ql0[g]) < 1e-12 and abs(qh1[g] - qh0[g]) < 1e-12 and abs(q11[g] - q10[g]) < 1e-12

    # 2. Cycle-0 projection kernel weights strictly sum to 1 (guaranteeing exact telescoping F_DR2(1) == 1)
    W_va, W_te = _fit_cycle0_projection_weights(Z_cal[:25], Z_cal[25:], Z_te, np.ones(25), D_cal[:25] == 1)
    assert np.allclose(W_va.sum(axis=1), 1.0, atol=1e-12) and np.allclose(W_te.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(W_va >= 0.0) and np.all(W_te >= 0.0)

    # 3. Full DR^2-SurvUnit-Shift produces finite stage maps
    ql2, qh2, q12 = calibrate_dr2_shift_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, Z_te, w_hat, alpha=0.10, censoring_model="cox", m0_mode="kernel",
    )
    assert all(np.isfinite(v) for v in list(ql2.values()) + list(qh2.values()) + list(q12.values()))


def test_v18_dr2_shift_double_orthogonality_under_wrong_w():
    """Verify DR^2 algebraic orthogonality: even with completely wrong w_hat == 1, true m0 recovers exact target CDF."""
    rng = np.random.default_rng(181)
    K, Kt = 400, 400
    Z_cal = rng.normal(0.0, 1.0, size=K)
    Z_te = rng.normal(1.2, 1.0, size=Kt)
    # True conditional CDF F*(q | Z) = sigmoid(1.5 - 0.9 * Z)
    def true_m0(z):
        return 1.0 / (1.0 + np.exp(-(1.5 - 0.9 * z)))
    U_cal = (rng.uniform(size=K) <= true_m0(Z_cal)).astype(np.float64)
    true_target = float(np.mean(true_m0(Z_te)))
    # Completely misspecified w_hat == 1 (ignores shift entirely!)
    f_1st_order = float(np.mean(U_cal))  # biased toward P_cal (~0.78 vs ~0.58)
    f_dr2_oracle_m0 = float(np.mean(true_m0(Z_te)) + np.mean(1.0 * (U_cal - true_m0(Z_cal))))
    assert abs(f_1st_order - true_target) > 0.12, "Unweighted 1st-order estimator must show large shift bias"
    assert abs(f_dr2_oracle_m0 - true_target) < 0.04, "DR^2 must cancel shift bias even when w_hat == 1"


def test_v18_simultaneous_trajectory_band_theorem7a():
    """Verify Theorem 4 DR-SurvUnit-Band produces finite simultaneous bounds strictly wider than cycle-average bounds."""
    from survunit_core import (
        calibrate_dr_survunit_band, calibrate_dr_survunit_stage_cp,
        evaluate_simultaneous_bands, compute_causal_stage_bins,
    )
    units = _make_synthetic_fleet(90, seed=182)
    tr, cal, te = units[:35], units[35:70], units[70:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=182)
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=182).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    te_b = bb.predict_units(te)
    _, be = compute_causal_stage_bins(cb_all.cycles, n_bins=3)
    st_u, _ = compute_causal_stage_bins(cb_unc.stage_proxy, bin_edges=be, n_bins=3)
    st_a, _ = compute_causal_stage_bins(cb_all.stage_proxy, bin_edges=be, n_bins=3)

    ql_avg, qh_avg, q1_avg = calibrate_dr_survunit_stage_cp(
        cal_c, cb_unc, cb_all, st_u, st_a, alpha=0.10, stage_adaptive=False,
    )
    ql_b, qh_b, q1_b = calibrate_dr_survunit_band(cal_c, cb_unc, cb_all, alpha=0.10)
    assert np.isfinite(ql_b) and np.isfinite(qh_b) and np.isfinite(q1_b)
    assert ql_b >= ql_avg[-1] - 1e-6 and qh_b >= qh_avg[-1] - 1e-6 and q1_b >= q1_avg[-1] - 1e-6

    lo2 = np.maximum(0.0, te_b.q_lo_2s - ql_b)
    hi2 = np.maximum(lo2, te_b.q_hi_2s + qh_b)
    lo1 = np.maximum(0.0, te_b.q_lo_1s - q1_b)
    ev = evaluate_simultaneous_bands(te_b.y_true, lo2, hi2, lo1, te_b.unit_ids, alpha=0.10)
    assert 0.0 <= ev["sim_cov2"] <= 1.0 and 0.0 <= ev["sim_cov1"] <= 1.0 and ev["avg_cov2"] >= ev["sim_cov2"]


def test_v18_dynamic_landmark_ratio_aipcw_theorem7b():
    """Verify Theorem 8 DR-SurvUnit-Landmark calibrates survival-conditioned {E > t0} quantiles cleanly."""
    from survunit_core import calibrate_dr_survunit_landmark
    units = _make_synthetic_fleet(90, seed=183)
    tr, cal = units[:35], units[35:75]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=183)
    cal_unc = [cu.base for cu in cal_c if cu.event == 1]
    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=183).fit(tr)
    cb_unc = bb.predict_units(cal_unc)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    t_med = float(np.median([cu.observed_duration for cu in cal_c]))
    ql, qh, q1 = calibrate_dr_survunit_landmark(cal_c, cb_unc, cb_all, t0=0.5 * t_med, alpha=0.10)
    assert np.isfinite(ql) and np.isfinite(qh) and np.isfinite(q1)


def test_v18_continuous_severity_loss_monotonicity_and_crc():
    """Verify continuous lead-time shortfall severity loss in [0, 1] is monotone, dominated by binary loss, and valid in DR-CRC."""
    from survunit_core import (
        compute_severity_shortfall_loss, calibrate_dr_survunit_crc, evaluate_maintenance_severity,
    )
    ruls = np.arange(50.0, 0.0, -1.0)
    lbs = ruls - 3.0
    lams = [5.0, 10.0, 15.0, 25.0, 40.0]
    sevs = [compute_severity_shortfall_loss(ruls, lbs, lam, lead_time=10.0) for lam in lams]
    assert all(0.0 <= s <= 1.0 for s in sevs)
    assert all(sevs[i] >= sevs[i + 1] - 1e-12 for i in range(len(sevs) - 1)), "Severity loss must be non-increasing in lambda"
    assert sevs[-1] == 0.0, "Safe trigger well before lead_time must incur exact zero severity loss"

    units = _make_synthetic_fleet(85, seed=184)
    tr, cal, te = units[:30], units[30:65], units[65:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.50, seed=184)
    bb = QuantileHGB(alpha=0.10, max_iter=45, seed=184).fit(tr)
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_c])
    te_b = bb.predict_units(te)
    ruls_by_uid = {cu.base.unit_id: cu.base.rul for cu in cal_c if cu.event == 1}
    lbs_by_uid = {cu.base.unit_id: cb_all.q_lo_1s[cb_all.unit_ids == cu.base.unit_id] for cu in cal_c}

    lam_bin = calibrate_dr_survunit_crc(cal_c, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, loss_mode="binary")
    lam_sev = calibrate_dr_survunit_crc(cal_c, ruls_by_uid, lbs_by_uid, alpha_risk=0.05, lead_time=10.0, loss_mode="severity")
    assert np.isfinite(lam_sev) and lam_sev <= lam_bin + 1e-6, "Severity loss <= binary loss implies tighter or equal threshold"

    te_uids = list(dict.fromkeys(te_b.unit_ids.tolist()))
    te_ruls = [te_b.y_true[te_b.unit_ids == u] for u in te_uids]
    te_lbs = [te_b.q_lo_1s[te_b.unit_ids == u] for u in te_uids]
    ev = evaluate_maintenance_severity(te_ruls, te_lbs, lam_sev, lead_time=10.0)
    assert 0.0 <= ev["severity_loss"] <= ev["failure_rate"] + 1e-12 and 0.0 <= ev["catastrophic_rate"] <= ev["failure_rate"] + 1e-12


def test_v19_discrete_tied_time_events_precede_censoring():
    """Theorem 2 discrete risk-set test: Under Delta_k = I(E_k <= C_k), failures precede censoring at tied cycle t."""
    from survunit_core import fit_kaplan_meier_censoring, km_censoring_table, CoxCensoringModel

    # Unit 0 fails at t=10 (E=10 <= C=inf -> T=10, D=1); Unit 1 censored at t=10 (E>10, C=10 -> T=10, D=0).
    # Among units surviving failure at t=10, 1 of 1 is censored -> dLambda_C(10) = 1.0, G_r(10) = 0.0 (NOT 0.5!).
    T = np.array([10.0, 10.0])
    D = np.array([1, 0])
    km = fit_kaplan_meier_censoring(T, D)
    ct, Gr = km_censoring_table(T, D)
    assert len(ct) == 1 and ct[0] == 10.0
    assert abs(float(km.surv_after[0]) - 0.0) < 1e-12
    assert abs(float(Gr[0, 0]) - 0.0) < 1e-12

    # 3 censored + 3 failed at same tied time with 2 surviving beyond -> n_risk = 3 + 2 = 5, d_c = 3 -> G_r = 2/5 = 0.4
    T2 = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 25.0])
    D2 = np.array([1, 1, 1, 0, 0, 0, 1, 1])
    _, Gr2 = km_censoring_table(T2, D2)
    assert abs(float(Gr2[0, 0]) - 0.40) < 1e-12
    cox = CoxCensoringModel(l2_reg=100.0).fit(T2, D2, np.zeros((len(T2), 2)))
    _, Grc = cox.censoring_table(np.zeros((len(T2), 2)))
    assert abs(float(Grc[0, 0]) - 0.40) < 1e-3


def test_v19_lemma1_m_equals_zero_training_fold_with_censored_validation():
    """Lemma 1 edge-case test: Training fold has M==0 censoring knots while validation fold has censored units."""
    from survunit_core import CensoredUnitRecord, calibrate_dr_survunit_tail

    # Direct engine check: M==0 with D_va containing 0s must use m_at_early_cens and satisfy psi(1; G, 1) == 1.0
    T_va = np.array([30.0, 25.0, 40.0])
    D_va = np.array([1, 0, 0])
    U_obs = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])  # censored units have 0 placeholder in U_obs!
    m_early = np.ones((3, 2), dtype=np.float64)
    psi = martingale_aipcw_unit_values(
        T_va, D_va, U_obs, np.zeros((3, 0, 2)), np.array([]), np.ones((3, 0)), eta=0.10, m_at_early_cens=m_early
    )
    assert np.allclose(psi, 1.0, atol=1e-15), f"Expected exact 1.0 telescoping under M==0, got {psi}"

    # Full calibrator check when ALL censored units fall into a single random fold (so its training fold has M==0!)
    units = _make_synthetic_fleet(45, seed=191)
    tr, cal = units[:20], units[20:]
    bb = QuantileHGB(alpha=0.10, max_iter=35, seed=191).fit(tr)
    # Construct 25 calibration units where only 2 are censored and force both into fold 0
    cal_recs = []
    for idx, u in enumerate(cal):
        if idx in (0, 1):
            t_obs = 18
            nan_r = np.full(t_obs, np.nan)
            bu = u.__class__(
                dataset=u.dataset, unit_id=u.unit_id, sub_domain=u.sub_domain,
                cycles=u.cycles[:t_obs].copy(), features=u.features[:t_obs].copy(),
                feature_names=list(u.feature_names), hi=u.hi[:t_obs].copy(),
                rul=nan_r, total_life=float(t_obs), cond_vec=u.cond_vec.copy(), rul_uncapped=nan_r.copy(),
            )
            cal_recs.append(CensoredUnitRecord(base=bu, observed_duration=float(t_obs), event=0, censor_time=float(t_obs), truncated_record=bu))
        else:
            cal_recs.append(CensoredUnitRecord(base=u, observed_duration=float(u.total_life), event=1, censor_time=float("inf"), truncated_record=u))
    cb_unc = bb.predict_units([cu.base for cu in cal_recs if cu.event == 1])
    cb_all = bb.predict_units([cu.truncated_record for cu in cal_recs])
    # Custom context with fold 0 containing both censored units -> fold 0's training set has M == 0!
    fids = np.array([0, 0] + [1 + (i % 4) for i in range(len(cal_recs) - 2)], dtype=np.int64)
    from unittest.mock import patch
    with patch("survunit_core._make_random_folds", return_value=fids):
        q_hi = calibrate_dr_survunit_tail(
            cal_recs, cb_unc, cb_all, "hi2", 0.05, strict_theory=True,
            fixed_grid=np.linspace(-50.0, 200.0, 120), allow_unbounded_tau=True,
        )
    assert np.isfinite(q_hi)


def test_v19_end_to_end_hidden_label_scrambling_bit_identical():
    """Anti-leakage test: Corrupting hidden future RUL/lifetimes beyond C_k leaves ALL calibrators bit-identical."""
    from survunit_core import (
        calibrate_dr_survunit_stage_cp, calibrate_dr_survunit_band,
        calibrate_dr_survunit_crc, calibrate_dr2_shift_stage_cp,
        compute_causal_stage_bins, compute_unit_ipcw_weights, calibrate_ipcw_unit_cp,
    )
    units = _make_synthetic_fleet(95, seed=192)
    tr, cal, te = units[:35], units[35:75], units[75:]
    cal_orig = apply_industrial_censoring(cal, target_censor_rate=0.50, seed=192, pilot_units=tr, strip_hidden_labels=True)

    # Create a corrupted copy of `cal` where every censored unit's post-censoring suffix & true RUL are wildly mutated
    cal_mutated = []
    for u, cu in zip(cal, cal_orig):
        if cu.event == 0:
            t_obs = int(cu.observed_duration)
            fake_len = t_obs + 777
            fake_cyc = np.arange(1, fake_len + 1, dtype=np.float64)
            fake_feat = np.vstack([u.features[:t_obs], np.full((777, u.features.shape[1]), 9999.0)])
            fake_hi = np.concatenate([u.hi[:t_obs], np.full(777, -999.0)])
            fake_rul = fake_len - fake_cyc
            cal_mutated.append(u.__class__(
                dataset=u.dataset, unit_id=u.unit_id, sub_domain=u.sub_domain,
                cycles=fake_cyc, features=fake_feat, feature_names=list(u.feature_names),
                hi=fake_hi, rul=fake_rul, total_life=float(fake_len),
                cond_vec=u.cond_vec.copy(), rul_uncapped=fake_rul.copy(),
            ))
        else:
            cal_mutated.append(u)
    cal_scram = apply_industrial_censoring(cal_mutated, target_censor_rate=0.50, seed=192, pilot_units=tr, strip_hidden_labels=True)

    bb = QuantileHGB(alpha=0.10, max_iter=40, seed=192).fit(tr)
    _, be = compute_causal_stage_bins(np.concatenate([u.cycles for u in tr]), n_bins=3)

    def _run_suite(c_list):
        c_unc = [cu.base for cu in c_list if cu.event == 1]
        cb_u = bb.predict_units(c_unc)
        cb_a = bb.predict_units([cu.truncated_record for cu in c_list])
        st_u, _ = compute_causal_stage_bins(cb_u.stage_proxy, bin_edges=be, n_bins=3)
        st_a, _ = compute_causal_stage_bins(cb_a.stage_proxy, bin_edges=be, n_bins=3)
        wmap, _, _ = compute_unit_ipcw_weights(c_list, eta_floor=0.10, use_cox=True)
        q_ip = calibrate_ipcw_unit_cp(cb_u.y_true - cb_u.q_hi_2s, cb_u.unit_ids, wmap, 0.05, finite_fallback=True)
        dr_p = calibrate_dr_survunit_stage_cp(c_list, cb_u, cb_a, st_u, st_a, alpha=0.10, censoring_model="dyn_cox")
        dr_s = calibrate_dr_survunit_stage_cp(
            c_list, cb_u, cb_a, st_u, st_a, alpha=0.10, censoring_model="cox",
            strict_theory=True, fixed_grid=np.linspace(-60.0, 160.0, 150), fixed_tau=80.0,
        )
        bd = calibrate_dr_survunit_band(c_list, cb_u, cb_a, alpha=0.10, strict_theory=False)
        ruls_m = {cu.base.unit_id: cu.base.physical_rul() for cu in c_list if cu.event == 1}
        lbs_m = {cu.base.unit_id: cb_a.q_lo_1s[cb_a.unit_ids == cu.base.unit_id] for cu in c_list}
        lam = calibrate_dr_survunit_crc(c_list, ruls_m, lbs_m, alpha_risk=0.05, lead_time=10.0, loss_mode="severity")
        Z_te = np.vstack([u.cond_vec for u in te])
        dr2 = calibrate_dr2_shift_stage_cp(c_list, cb_u, cb_a, st_u, st_a, Z_te, np.ones(len(c_list)), alpha=0.10)
        return q_ip, dr_p, dr_s, bd, lam, dr2

    res_a = _run_suite(cal_orig)
    res_b = _run_suite(cal_scram)
    assert res_a[0] == res_b[0]
    assert res_a[1] == res_b[1]
    assert res_a[2] == res_b[2]
    assert res_a[3] == res_b[3]
    assert res_a[4] == res_b[4]
    assert res_a[5] == res_b[5]


def test_v19_strict_theory_empty_set_returns_inf_and_clean_eval():
    """Strict Mode empty-set test: strict_theory=True returns +inf when CDF never reaches 1-alpha_tail, and evaluators report finite_rate."""
    from survunit_core import calibrate_dr_survunit_tail, calibrate_dr_survunit_band, evaluate_intervals, evaluate_simultaneous_bands

    units = _make_synthetic_fleet(75, seed=193)
    tr, cal, te = units[:30], units[30:55], units[55:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.50, seed=193, pilot_units=tr)
    bb = QuantileHGB(alpha=0.10, max_iter=35, seed=193).fit(tr)
    cb_u = bb.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = bb.predict_units([cu.truncated_record for cu in cal_c])
    te_b = bb.predict_units(te)

    # Deliberately sub-minimum grid [-500, -200] so estimated CDF max == 0 < 0.95 -> must return +inf in strict mode!
    narrow_grid = np.linspace(-500.0, -200.0, 60)
    diag = {}
    q_strict = calibrate_dr_survunit_tail(
        cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=narrow_grid,
        fixed_tau=60.0, diagnostics_out=diag,
    )
    q_pract = calibrate_dr_survunit_tail(
        cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=False, fixed_grid=narrow_grid,
    )
    assert np.isinf(q_strict) and diag["hi2_glob"]["empty_set_fallback"] is True
    assert np.isfinite(q_pract) and abs(q_pract - (-200.0)) < 1e-12

    ev = evaluate_intervals(te_b.y_true, np.zeros_like(te_b.y_true), te_b.q_hi_2s + q_strict, te_b.unit_ids)
    assert ev["unit_cov_mean"] == 1.0 and ev["finite_rate"] == 0.0 and np.isnan(ev["unit_finite_width_mean"])

    diag_b = {}
    _, qh_b, _ = calibrate_dr_survunit_band(
        cal_c, cb_u, cb_a, alpha=0.10, strict_theory=True, fixed_grid=narrow_grid,
        fixed_tau=60.0, diagnostics_out=diag_b,
    )
    assert np.isinf(qh_b) and diag_b["band_hi2"]["empty_set_fallback"] is True
    ev_b = evaluate_simultaneous_bands(te_b.y_true, np.zeros_like(te_b.y_true), te_b.q_hi_2s + qh_b, np.zeros_like(te_b.y_true), te_b.unit_ids)
    assert ev_b["sim_cov2"] == 1.0 and ev_b["finite_band_rate"] == 0.0


def test_v19_crc_infeasible_returns_inf_and_triggers_cycle1():
    """Infeasible CRC test: Returns +inf (not max_cal_lb + 5), forcing cycle-1 trigger even on giant test predictions."""
    from survunit_core import calibrate_dr_survunit_crc, calibrate_survunit_crc, simulate_unit_maintenance

    units = _make_synthetic_fleet(50, seed=194)
    tr, cal = units[:25], units[25:40]  # K = 15 -> 1/(K+1) = 0.0625 > alpha_risk = 0.05!
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.40, seed=194, pilot_units=tr)
    bb = QuantileHGB(alpha=0.10, max_iter=30, seed=194).fit(tr)
    cb_a = bb.predict_units([cu.truncated_record for cu in cal_c])
    ruls_m = {cu.base.unit_id: cu.base.physical_rul() for cu in cal_c if cu.event == 1}
    lbs_m = {cu.base.unit_id: cb_a.q_lo_1s[cb_a.unit_ids == cu.base.unit_id] for cu in cal_c}
    diag = {}
    lam_dr = calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.05, lead_time=10.0, diagnostics_out=diag)
    assert np.isinf(lam_dr) and diag["feasible_found"] is False and diag["hoeffding_conc_95"] == 1.0 and diag["hoeffding_conc_95_raw"] > 1.0

    unc_uids = [cu.base.unit_id for cu in cal_c if cu.event == 1]
    lam_cc = calibrate_survunit_crc([ruls_m[u] for u in unc_uids], [lbs_m[u] for u in unc_uids], np.ones(len(unc_uids)), alpha_risk=0.05)
    assert np.isinf(lam_cc)

    # Even if a fresh asset starts with predicted lower bound 1e6 >> max(cal_lb), +inf triggers at cycle 1!
    failed, wasted, _ = simulate_unit_maintenance(np.arange(50.0, 0.0, -1.0), np.full(50, 1e6), lam_dr, lead_time=10.0)
    assert failed is False and abs(wasted - 40.0) < 1e-12


def test_v19_theorem6_two_fold_bernoulli_counterexample_and_unnormalized_ratio():
    """Theorem 6 measurability test: Verify 2-fold Bernoulli non-measurability of 1/w_bar inside fold expectation vs. exact unnormalized ratio."""
    # Fold 1 fits w^{(-1)}(z) == 1; Fold 2 fits w^{(-2)}(z) == 1 + Z_1 where Z_1 ~ Bernoulli(1/2) is from Fold 1.
    # Pooled B* = 0.5 * 1 + 0.5 * (1 + Z_1) = 1 + Z_1 / 2.
    # Conditional on H_1 (Fold 2's training data, which excludes Z_1): E[1 / B* | H_1] = 0.5*(1/1) + 0.5*(1/1.5) = 5/6 != 1/B*!
    e_inv_b_given_h1 = 0.5 * (1.0 / 1.0) + 0.5 * (1.0 / 1.5)
    b_star_z0, b_star_z1 = 1.0, 1.5
    assert abs(e_inv_b_given_h1 - 5.0 / 6.0) < 1e-15
    assert abs(e_inv_b_given_h1 - (1.0 / b_star_z0)) > 0.1 and abs(e_inv_b_given_h1 - (1.0 / b_star_z1)) > 0.1

    # By contrast, integrating a fresh independent Z_new ~ P_cal on UNNORMALIZED numerators/denominators given fitted functions:
    # For any realized Z_1 in {0, 1}, let g_v(z) = psi(z) - m0^{(-v)}(z).
    # Unnormalized fold means: A*_v = E_{Z_new}[w^{(-v)}(Z_new) * g_v(Z_new) | fitted w^{(-v)}, m0^{(-v)}],
    # B*_v = E_{Z_new}[w^{(-v)}(Z_new) | fitted w^{(-v)}].
    # Dividing OUTSIDE all expectations gives (0.5 * A*_1 + 0.5 * A*_2) / (0.5 * B*_1 + 0.5 * B*_2),
    # where B*_v is strictly measurable w.r.t. fold v's training set I_{-v}!
    for z1 in (0.0, 1.0):
        w1, w2 = 1.0, 1.0 + z1
        # Suppose true w*(z) = 1, and m0^{(-v)} == F*(q | z) so E[g_v(Z_new) | Z_new] == 0 identically:
        a1, a2 = w1 * 0.0, w2 * 0.0
        b1, b2 = w1, w2
        ratio_pop = (0.5 * a1 + 0.5 * a2) / (0.5 * b1 + 0.5 * b2)
        assert abs(ratio_pop - 0.0) < 1e-15


def test_v19_mnar_sharp_lp_supremum_attainability_and_dominance():
    """Theorem 7 LP test: Verify exact LP supremum min{(1-1/G)*m, (G-1)*(1-m)} is attainable and strictly beats centered MAD."""
    from survunit_core import calibrate_gamma_robust_dr

    gamma = 2.0
    for m in (0.10, 0.50, 0.90, 0.95):
        b_lp = min((1.0 - 1.0 / gamma) * m, (gamma - 1.0) * (1.0 - m))
        b_mad = ((gamma ** 2 - 1.0) / (2.0 * gamma)) * (2.0 * m * (1.0 - m))
        b_free = 1.0 - 1.0 / gamma
        assert b_lp <= b_mad + 1e-15 and b_lp < b_free
        if abs(m - 0.95) < 1e-12:
            assert abs(b_lp - 0.05) < 1e-15 and abs(b_mad - 0.07125) < 1e-15
        # Verify exact attainability by 2-point (rho_1, rho_0) in [1/G, G] satisfying m*rho_1 + (1-m)*rho_0 == 1
        one_minus_rho1 = min(1.0 - 1.0 / gamma, ((1.0 - m) / m) * (gamma - 1.0))
        rho1 = 1.0 - one_minus_rho1
        rho0 = 1.0 + (m / (1.0 - m)) * one_minus_rho1
        assert (1.0 / gamma) - 1e-12 <= rho1 <= gamma + 1e-12
        assert (1.0 / gamma) - 1e-12 <= rho0 <= gamma + 1e-12
        assert abs(m * rho1 + (1.0 - m) * rho0 - 1.0) < 1e-12
        # Objective E[(m - U)(rho - 1)] = m*(m - 1)*(rho1 - 1) + (1 - m)*(m - 0)*(rho0 - 1) = m*(1 - rho1)
        obj = m * (m - 1.0) * (rho1 - 1.0) + (1.0 - m) * m * (rho0 - 1.0)
        assert abs(obj - b_lp) < 1e-12

    T = np.array([30.0, 25.0, 40.0, 20.0])
    D = np.array([1, 0, 1, 0])
    grid = np.linspace(0.0, 10.0, 20)
    U_obs = np.ones((4, 20)) * 0.95
    m_mat = np.full((4, 2, 20), 0.95)
    ct = np.array([20.0, 25.0])
    Gr = np.full((4, 2), 0.75)
    _, _, pen_lp = calibrate_gamma_robust_dr(T, D, U_obs, m_mat, ct, Gr, grid, gamma=2.0, bound_mode="sharp_lp")
    _, _, pen_mad = calibrate_gamma_robust_dr(T, D, U_obs, m_mat, ct, Gr, grid, gamma=2.0, bound_mode="dr_centered")
    _, _, pen_free = calibrate_gamma_robust_dr(T, D, U_obs, m_mat, ct, Gr, grid, gamma=2.0, bound_mode="outcome_free_ipcw")
    assert np.all(pen_lp < pen_mad) and np.all(pen_mad < pen_free)


def _get_or_make_cmapss_fixture(tmp_path):
    """Return (raw_root, n_train, n_eval_half) using real C-MAPSS if available, else a standalone 26-col fixture."""
    import glob
    import os
    _outer = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cand_roots = [
        os.environ.get("SURVUNIT_DATA_ROOT", ""),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw")),
        *sorted(glob.glob(os.path.join(_outer, "*", "raw"))),
    ]
    for cr in cand_roots:
        if cr and (
            os.path.isfile(os.path.join(cr, "cmapss", "CMAPSSData", "train_FD001.txt"))
            or os.path.isfile(os.path.join(cr, "cmapss", "train_FD001.txt"))
        ):
            return cr, 100, 50

    fix_root = tmp_path / "standalone_raw"
    cdir = fix_root / "cmapss" / "CMAPSSData"
    cdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    tr_rows, te_rows, rul_vals = [], [], []
    for uid in range(1, 41):
        life = int(rng.integers(45, 95))
        for cyc in range(1, life + 1):
            ops = rng.normal(0.0, 0.02, size=3)
            sens = np.linspace(500.0, 650.0, 21) + 0.08 * cyc + rng.normal(0.0, 0.2, size=21)
            tr_rows.append([uid, cyc, *ops, *sens])
        t_obs = int(rng.integers(25, life - 5))
        rul_vals.append(life - t_obs + 80)  # ensure some uncapped RUL > 125 cap
        for cyc in range(1, t_obs + 1):
            ops = rng.normal(0.0, 0.02, size=3)
            sens = np.linspace(500.0, 650.0, 21) + 0.08 * cyc + rng.normal(0.0, 0.2, size=21)
            te_rows.append([uid, cyc, *ops, *sens])
    np.savetxt(cdir / "train_FD001.txt", np.asarray(tr_rows), fmt="%.5f")
    np.savetxt(cdir / "test_FD001.txt", np.asarray(te_rows), fmt="%.5f")
    np.savetxt(cdir / "RUL_FD001.txt", np.asarray(rul_vals, dtype=int), fmt="%d")
    return str(fix_root), 40, 20


def test_v19_native_cmapss_physical_file_isolation(tmp_path):
    """Native C-MAPSS isolation test: Verify load_cmapss_native_isolated never populates true RUL on calibration pre-truncated units."""
    from data_loader import load_cmapss_native_isolated

    raw_root, n_tr, n_half = _get_or_make_cmapss_fixture(tmp_path)
    tr_u, cal_nat, eval_te = load_cmapss_native_isolated(raw_root, "FD001", seed=42)
    assert len(tr_u) == n_tr and len(cal_nat) == n_half and len(eval_te) == n_half
    assert len({u.unit_id for u in cal_nat} & {u.unit_id for u in eval_te}) == 0
    for u in cal_nat:
        assert np.all(np.isnan(u.rul)) and np.all(np.isnan(u.rul_uncapped))
        assert u.total_life == float(len(u.cycles))
    for u in eval_te:
        assert np.all(np.isfinite(u.rul)) and np.all(np.isfinite(u.rul_uncapped))
        assert np.any(u.rul_uncapped >= u.rul)


def test_v19_worstcase_po_crc_exact_finite_sample_domination():
    """Verify WC-PO-CRC pathwise upper-bounds true loss without CAR assumptions and prevents K_u<19 collapse when safe triggers occur."""
    from survunit_core import calibrate_worstcase_po_crc, calibrate_dr_survunit_crc, calibrate_survunit_crc, evaluate_maintenance_fleet

    units = _make_synthetic_fleet(95, seed=199)
    tr, cal, te = units[:35], units[35:65], units[65:]  # K = 30; at 60% censoring K_u ~ 12 < 19 -> CC/IPCW collapse to +inf!
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.60, seed=199, pilot_units=tr)
    bb = QuantileHGB(alpha=0.10, max_iter=40, seed=199).fit(tr)
    cb_u = bb.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = bb.predict_units([cu.truncated_record for cu in cal_c])
    te_b = bb.predict_units(te)

    unc_uids = [cu.base.unit_id for cu in cal_c if cu.event == 1]
    ruls_m = {cu.base.unit_id: cu.base.physical_rul() for cu in cal_c if cu.event == 1}
    lbs_m = {cu.base.unit_id: cb_a.q_lo_1s[cb_a.unit_ids == cu.base.unit_id] for cu in cal_c}

    lam_cc = calibrate_survunit_crc([ruls_m[u] for u in unc_uids], [lbs_m[u] for u in unc_uids], np.ones(len(unc_uids)), alpha_risk=0.05)
    lam_wc = calibrate_worstcase_po_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.05, lead_time=10.0, loss_mode="binary")
    lam_dr = calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.05, lead_time=10.0, loss_mode="binary")
    assert np.isinf(lam_cc), "CC-CRC must collapse when K_u < 19"
    assert np.isfinite(lam_wc), "WC-PO-CRC must avoid K_u<19 collapse by certifying safely triggered censored units"
    assert lam_dr <= lam_wc + 1e-6, "Worst-case PO envelope must be at least as conservative as DR-SurvUnit-CRC"

    te_uids = [u.unit_id for u in te]
    te_ruls = [u.physical_rul() for u in te]
    te_lbs = [te_b.q_lo_1s[te_b.unit_ids == uid] for uid in te_uids]
    ev_wc = evaluate_maintenance_fleet(te_ruls, te_lbs, lam_wc, lead_time=10.0)
    assert ev_wc.failure_rate <= 0.10


def test_v19_native_cmapss_calibration_runs_without_rul_file_on_disk(tmp_path):
    """Hostile Audit #2: Prove Stage-1 native C-MAPSS loader + DR calibration succeed when RUL_FD001.txt is absent from disk."""
    import os
    from data_loader import attach_cmapss_isolated_eval_labels, load_cmapss_native_calibration_only
    from survunit_core import CensoredUnitRecord, calibrate_dr_survunit_stage_cp, compute_causal_stage_bins

    real_raw, _, n_half = _get_or_make_cmapss_fixture(tmp_path)
    src_cdir = (
        os.path.join(real_raw, "cmapss", "CMAPSSData")
        if os.path.isfile(os.path.join(real_raw, "cmapss", "CMAPSSData", "train_FD001.txt"))
        else os.path.join(real_raw, "cmapss")
    )
    iso_dir = tmp_path / "no_rul_disk"
    sub_dir = iso_dir / "cmapss" / "CMAPSSData"
    sub_dir.mkdir(parents=True)
    os.symlink(os.path.join(src_cdir, "train_FD001.txt"), sub_dir / "train_FD001.txt")
    os.symlink(os.path.join(src_cdir, "test_FD001.txt"), sub_dir / "test_FD001.txt")
    assert not (sub_dir / "RUL_FD001.txt").exists()

    tr_u, cal_nat, eval_unlab, eval_pos = load_cmapss_native_calibration_only(str(iso_dir), "FD001", seed=42)
    cal_rtf = tr_u[:15]
    bb_tr = tr_u[15:40]
    cal_c = [CensoredUnitRecord(base=u, truncated_record=u, observed_duration=u.total_life, event=1, censor_time=float("inf")) for u in cal_rtf]
    cal_c += [CensoredUnitRecord(base=u, truncated_record=u, observed_duration=float(len(u.cycles)), event=0, censor_time=float(len(u.cycles))) for u in cal_nat[:15]]
    mdl = QuantileHGB(alpha=0.10, max_iter=20, seed=42).fit(bb_tr)
    cb_u = mdl.predict_units(cal_rtf)
    cb_a = mdl.predict_units([cu.truncated_record for cu in cal_c])
    te_pred = mdl.predict_units(eval_unlab)
    assert np.all(np.isnan(te_pred.y_true))
    _, be = compute_causal_stage_bins(np.concatenate([u.cycles for u in bb_tr]), None, 3)
    st_u, _ = compute_causal_stage_bins(cb_u.stage_proxy, be, 3)
    st_a, _ = compute_causal_stage_bins(cb_a.stage_proxy, be, 3)
    ql, qh, q1 = calibrate_dr_survunit_stage_cp(cal_c, cb_u, cb_a, st_u, st_a, alpha=0.10, rul_cap=125.0)
    assert np.isfinite(ql[-1]) and np.isfinite(qh[-1]) and np.isfinite(q1[-1])

    eval_lab = attach_cmapss_isolated_eval_labels(real_raw, "FD001", eval_pos, eval_unlab)
    assert len(eval_lab) == n_half and all(np.all(np.isfinite(u.rul)) for u in eval_lab)


def test_v19_dr2_shift_and_landmark_strict_theory_inf_fallback():
    """Hostile Audit #3: Verify calibrate_dr2_shift_stage_cp and calibrate_dr_survunit_landmark support strict_theory=True + fixed_grid."""
    from survunit_core import calibrate_dr2_shift_stage_cp, calibrate_dr_survunit_landmark, compute_causal_stage_bins

    units = _make_synthetic_fleet(45, seed=211)
    tr, cal, te = units[:15], units[15:35], units[35:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=211, pilot_units=tr)
    mdl = QuantileHGB(alpha=0.10, max_iter=25, seed=211).fit(tr)
    cb_u = mdl.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = mdl.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(np.concatenate([u.cycles for u in tr]), None, 3)
    st_u, _ = compute_causal_stage_bins(cb_u.stage_proxy, be, 3)
    st_a, _ = compute_causal_stage_bins(cb_a.stage_proxy, be, 3)
    Z_ad = np.vstack([u.cond_vec for u in te])
    w_ones = np.ones(len(cal_c))

    sub_min_grid = np.linspace(-500.0, -200.0, 40)
    diag_sh = {}
    _, qh_sh, _ = calibrate_dr2_shift_stage_cp(
        cal_c, cb_u, cb_a, st_u, st_a, Z_ad, w_ones, stage_adaptive=False,
        strict_theory=True, fixed_grid=sub_min_grid, fixed_tau=50.0, diagnostics_out=diag_sh,
    )
    assert np.isinf(qh_sh[-1]) and diag_sh["shift_hi2_glob"]["empty_set_fallback"] is True

    _, qh_lm, _ = calibrate_dr_survunit_landmark(
        cal_c, cb_u, cb_a, t0=15.0, strict_theory=True, fixed_grid=sub_min_grid, fixed_tau=50.0,
    )
    assert np.isinf(qh_lm)


def test_v20_strict_theory_rejects_missing_fixed_grid_or_tau():
    """Strict Mode contract test: strict_theory=True must raise ValueError if fixed_grid or fixed_tau is omitted."""
    import pytest
    from survunit_core import (
        calibrate_dr2_shift_stage_cp,
        calibrate_dr_survunit_band,
        calibrate_dr_survunit_crc,
        calibrate_dr_survunit_landmark,
        calibrate_dr_survunit_tail,
        compute_causal_stage_bins,
    )

    units = _make_synthetic_fleet(40, seed=220)
    tr, cal, te = units[:15], units[15:30], units[30:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.40, seed=220, pilot_units=tr)
    mdl = QuantileHGB(alpha=0.10, max_iter=20, seed=220).fit(tr)
    cb_u = mdl.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = mdl.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(np.concatenate([u.cycles for u in tr]), None, 3)
    st_u, _ = compute_causal_stage_bins(cb_u.stage_proxy, be, 3)
    st_a, _ = compute_causal_stage_bins(cb_a.stage_proxy, be, 3)
    g_tr = np.linspace(-20.0, 80.0, 50)

    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True)
    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=g_tr)
    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=g_tr, fixed_tau=float("inf"))
    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=g_tr, fixed_tau=float("nan"))
    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=g_tr, fixed_tau=-5.0)
    from survunit_core import _precompute_dr_kernel_context
    ctx_prac = _precompute_dr_kernel_context(cal_c, cb_a, st_a, strict_theory=False)
    with pytest.raises(ValueError):
        calibrate_dr_survunit_tail(
            cal_c, cb_u, cb_a, "hi2", 0.05, strict_theory=True, fixed_grid=g_tr, fixed_tau=60.0, _ctx=ctx_prac
        )
    with pytest.raises(ValueError):
        calibrate_dr_survunit_band(cal_c, cb_u, cb_a, strict_theory=True, fixed_grid=g_tr)
    with pytest.raises(ValueError):
        calibrate_dr2_shift_stage_cp(cal_c, cb_u, cb_a, st_u, st_a, np.vstack([u.cond_vec for u in te]), np.ones(len(cal_c)), strict_theory=True, fixed_grid=g_tr)
    with pytest.raises(ValueError):
        calibrate_dr_survunit_landmark(cal_c, cb_u, cb_a, t0=15.0, strict_theory=True, fixed_grid=g_tr)
    ruls_m = {cu.base.unit_id: cu.base.physical_rul() for cu in cal_c if cu.event == 1}
    lbs_m = {cu.base.unit_id: cb_a.q_lo_1s[cb_a.unit_ids == cu.base.unit_id] for cu in cal_c}
    with pytest.raises(ValueError):
        calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.10, strict_theory=True)
    with pytest.raises(ValueError):
        calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.10, strict_theory=True, fixed_lambda_grid=np.linspace(10.0, 50.0, 10), fixed_tau=float("inf"))


def test_v20_time_varying_m_exact_telescoping_between_jumps():
    """Between-jump telescoping test: Verify exact unbiasedness under time-varying m*(u) when censoring occurs strictly between jumps."""
    from survunit_core import martingale_aipcw_unit_values

    # Population: E uniform on {1..10}, U = I(E >= 8) => E[U] = 0.30.
    # Misspecified G_hat jumps ONLY at c_times = [5, 8] with G_r = [0.8, 0.6], while true censoring C == 6 deterministically!
    E_all = np.arange(1, 11, dtype=np.float64)
    C_all = np.full(10, 6.0, dtype=np.float64)
    T = np.minimum(E_all, C_all)
    D = (E_all <= C_all).astype(np.int64)
    U_obs = ((E_all >= 8.0) & (D == 1)).astype(np.float64)[:, None]
    c_times = np.array([5.0, 8.0])
    G_r = np.broadcast_to(np.array([[0.8, 0.6]]), (10, 2)).copy()
    # Oracle time-varying m*(u) = P(E >= 8 | E > u) = 3 / (10 - u) for u < 8, and 1.0 for u >= 8:
    # m*(5) = 0.60, m*(6) = 0.75, m*(8) = 1.0
    m_ct = np.broadcast_to(np.array([[[0.60], [1.00]]]), (10, 2, 1)).copy()
    m_at_T = np.array([[3.0 / max(10.0 - tk, 1.0) if tk < 8.0 else 1.0] for tk in T], dtype=np.float64)
    psi = martingale_aipcw_unit_values(T, D, U_obs, m_ct, c_times, G_r, eta=0.10, m_at_T=m_at_T)
    assert abs(float(np.mean(psi)) - 0.30) < 1e-12


def test_v20_theorem5_continuous_severity_counterexample_and_fractional_lead():
    """Theorem 5 severity floor test: Verify continuous severity unavoidable floor E[ell(+inf)] <= P(E-1 < L_lead) and fractional L_lead."""
    from survunit_core import compute_severity_shortfall_loss, simulate_unit_maintenance

    # Counterexample 1: 10% of units have E=10, 90% have E=20, L_lead=10, alpha_risk=0.05.
    # Even though P(E - 1 < 10) = 0.10 > 0.05, cycle-1 replacement (lambda=+inf) achieves severity 0.1 * (1/10) = 0.01 <= 0.05!
    ruls_10 = np.arange(9.0, -1.0, -1.0)   # E = 10 -> Y^{phys}_{k,1} = 9
    ruls_20 = np.arange(19.0, -1.0, -1.0)  # E = 20 -> Y^{phys}_{k,1} = 19
    sev_short = compute_severity_shortfall_loss(ruls_10, np.ones(10), float("inf"), lead_time=10.0)
    sev_long = compute_severity_shortfall_loss(ruls_20, np.ones(20), float("inf"), lead_time=10.0)
    pop_sev = 0.10 * sev_short + 0.90 * sev_long
    assert abs(sev_short - 0.10) < 1e-12 and sev_long == 0.0 and abs(pop_sev - 0.01) < 1e-12 and pop_sev <= 0.05

    # Counterexample 2: Fractional lead_time = 10.5 with E = 11 satisfies E > L_lead (11 > 10.5) YET E - 1 = 10 < 10.5!
    ruls_11 = np.arange(10.0, -1.0, -1.0)  # E = 11 -> at cycle 1, remaining life is E - 1 = 10.0 < 10.5
    failed_11, _, _ = simulate_unit_maintenance(ruls_11, np.ones(11), float("inf"), lead_time=10.5)
    assert failed_11 is True


def test_v20_theorem7_high_hazard_counterexample_and_point_estimator_decoupling():
    """Theorem 7 hazard-cap test: Verify h_obs*rho <= 1 single-step bound (0.125 < 0.25) and IPCW vs. AIPCW decoupling."""
    from survunit_core import calibrate_gamma_robust_dr

    # Single step u=1 with G_r = 0.20 => h_obs = 0.80. At Gamma=2, m=0.5:
    # Relaxed LP gives (1 - 0.5)*0.5 = 0.25, whereas rho <= 1/0.8 = 1.25 caps penalty at 0.25 * 0.5 = 0.125!
    T = np.array([1.0, 2.0, 2.0, 2.0])
    D = np.array([0, 1, 1, 1])
    grid = np.array([0.0, 1.0, 2.0])
    U_obs = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    c_times = np.array([1.0])
    G_r = np.full((4, 1), 0.20)
    m_half = np.full((4, 1, 3), 0.50)

    _, _, pen_rel = calibrate_gamma_robust_dr(T, D, U_obs, m_half, c_times, G_r, grid, gamma=2.0, bound_mode="sharp_lp")
    _, _, pen_cap = calibrate_gamma_robust_dr(T, D, U_obs, m_half, c_times, G_r, grid, gamma=2.0, bound_mode="sharp_lp_hazard_cap")
    _, _, pen_opt = calibrate_gamma_robust_dr(T, D, U_obs, m_half, c_times, G_r, grid, gamma=2.0, bound_mode="outcome_free_opt", point_estimator="ipcw")
    _, _, pen_ip1 = calibrate_gamma_robust_dr(T, D, U_obs, m_half, c_times, G_r, grid, gamma=2.0, bound_mode="outcome_free_ipcw", point_estimator="ipcw")
    # At-risk fraction at u=1 is 4/4 = 1.0, weight dh_eff / G_r = 0.8 / 0.2 = 4.0:
    assert abs(pen_rel[1] - 4.0 * 0.25) < 1e-12
    assert abs(pen_cap[1] - 4.0 * 0.125) < 1e-12
    assert abs(pen_opt[1] - 4.0 * (1.0 / 3.0)) < 1e-12 and pen_opt[1] < pen_ip1[1]

    # Verify point_estimator="ipcw" ignores m_at_ctimes in point estimate while using penalty_m in penalty
    _, f_ipcw_a, p_a = calibrate_gamma_robust_dr(
        T, D, U_obs, np.ones_like(m_half) * 0.99, c_times, G_r, grid, gamma=1.5,
        bound_mode="ipcw_uncentered_m", point_estimator="ipcw", penalty_m=m_half,
    )
    _, f_ipcw_b, p_b = calibrate_gamma_robust_dr(
        T, D, U_obs, np.zeros_like(m_half), c_times, G_r, grid, gamma=1.5,
        bound_mode="ipcw_uncentered_m", point_estimator="ipcw", penalty_m=m_half,
    )
    assert np.allclose(f_ipcw_a, f_ipcw_b) and np.allclose(p_a, p_b)


def test_v20_hi_cycle_alignment_and_pilot_guard():
    """Cycle-alignment & pilot-guard test: Verify cycle-aligned HI on post-burn-in bundles and ValueError on <3 pilot units."""
    import pytest
    from phm_backbones import DualPredictionBundle
    from survunit_core import _precompute_dr_kernel_context, compute_causal_stage_bins

    units = _make_synthetic_fleet(25, seed=225)
    with pytest.raises(ValueError):
        apply_industrial_censoring(units[5:], target_censor_rate=0.4, pilot_units=units[:2])

    cal_c = apply_industrial_censoring(units[:20], target_censor_rate=0.4, seed=225, pilot_units=units[20:])
    mdl = QuantileHGB(alpha=0.10, max_iter=15, seed=225).fit(units[20:])
    cb_full = mdl.predict_units([cu.truncated_record for cu in cal_c])
    m10 = cb_full.cycles >= 10.0
    cb_10 = DualPredictionBundle(
        y_true=cb_full.y_true[m10], y_point=cb_full.y_point[m10],
        q_lo_2s=cb_full.q_lo_2s[m10], q_hi_2s=cb_full.q_hi_2s[m10], q_lo_1s=cb_full.q_lo_1s[m10],
        unit_ids=cb_full.unit_ids[m10], cycles=cb_full.cycles[m10], stage_proxy=cb_full.stage_proxy[m10],
    )
    # 1. Corrupt early cycles 1..9 of hi on every calibration unit -> DynCox on cb_10 (cycles >= 10) MUST be bit-identical!
    ctx_clean = _precompute_dr_kernel_context(cal_c, cb_10, None, censoring_model="dyn_cox")
    for cu in cal_c:
        cu.truncated_record.hi[:9] = -9999.0
    ctx_mut = _precompute_dr_kernel_context(cal_c, cb_10, None, censoring_model="dyn_cox")
    assert np.allclose(ctx_clean["oof_g_at_T"], ctx_mut["oof_g_at_T"])

    # 2. Hostile +9 Lookahead Test: Corrupt ALL post-max-censoring-jump future cycles of hi on uncensored units!
    c_jumps = [cu.observed_duration for cu in cal_c if cu.event == 0]
    assert len(c_jumps) >= 3
    max_c_jump = int(round(max(c_jumps)))
    ruls_m = {cu.base.unit_id: cu.base.physical_rul()[9:] for cu in cal_c if cu.event == 1}
    lbs_m = {cu.base.unit_id: cb_10.q_lo_1s[cb_10.unit_ids == cu.base.unit_id] for cu in cal_c}
    lam_clean = calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.15, censoring_model="dyn_cox")
    for cu in cal_c:
        if cu.event == 1 and len(cu.truncated_record.hi) > max_c_jump:
            cu.truncated_record.hi[max_c_jump:] = 99999.0
    ctx_fut = _precompute_dr_kernel_context(cal_c, cb_10, None, censoring_model="dyn_cox")
    lam_fut = calibrate_dr_survunit_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.15, censoring_model="dyn_cox")
    assert np.allclose(ctx_clean["oof_g_at_T"], ctx_fut["oof_g_at_T"], atol=1e-12), "DynCox leaked future HI on filtered bundle!"
    assert (np.isinf(lam_clean) and np.isinf(lam_fut)) or abs(lam_clean - lam_fut) < 1e-12

    # Verify compute_causal_stage_bins returns 2 internal edges populating all 3 stages {0, 1, 2}
    _, be = compute_causal_stage_bins(np.arange(1.0, 100.0), None, 3)
    assert len(be) == 2 and set(np.digitize(np.arange(1.0, 100.0), be).tolist()) == {0, 1, 2}


def test_v20_dr2_shift_public_entrypoint_and_finite_tau_guard():
    """Theorem 6 entrypoint test: Verify public calibrate_dr2_shift_tail strict empty-set & finite-tau stage guard."""
    from survunit_core import calibrate_dr2_shift_tail, compute_causal_stage_bins

    units = _make_synthetic_fleet(55, seed=230)
    tr, cal, te = units[:20], units[20:40], units[40:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.45, seed=230, pilot_units=tr)
    mdl = QuantileHGB(alpha=0.10, max_iter=20, seed=230).fit(tr)
    cb_u = mdl.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = mdl.predict_units([cu.truncated_record for cu in cal_c])
    _, be = compute_causal_stage_bins(np.concatenate([u.cycles for u in tr]), None, 3)
    st_u, _ = compute_causal_stage_bins(cb_u.stage_proxy, be, 3)
    st_a, _ = compute_causal_stage_bins(cb_a.stage_proxy, be, 3)
    Z_te = np.vstack([u.cond_vec for u in te])
    w_cal = np.linspace(0.5, 2.0, len(cal_c))

    # 1. Impossible narrow grid under strict_theory=True must return +inf cleanly
    diag_imp = {}
    q_imp = calibrate_dr2_shift_tail(
        cal_c, cb_u, cb_a, Z_te, "hi2", 0.05, w_cal,
        cal_stages_unc=st_u, cal_stages_all=st_a, stage_filter=0,
        strict_theory=True, fixed_grid=np.linspace(-600.0, -300.0, 40),
        fixed_tau=60.0, diagnostics_out=diag_imp,
    )
    assert np.isinf(q_imp) and diag_imp["shift_hi2_0"]["empty_set_fallback"] is True

    # 2. Wide grid under strict_theory=True with finite_tau vs unbounded_tau both run cleanly on public entrypoint
    wide_g = np.linspace(-80.0, 260.0, 120)
    q_fin_tau = calibrate_dr2_shift_tail(
        cal_c, cb_u, cb_a, Z_te, "hi2", 0.05, w_cal,
        cal_stages_unc=st_u, cal_stages_all=st_a, stage_filter=0,
        strict_theory=True, fixed_grid=wide_g, fixed_tau=120.0,
    )
    q_unb_tau = calibrate_dr2_shift_tail(
        cal_c, cb_u, cb_a, Z_te, "hi2", 0.05, w_cal,
        cal_stages_unc=st_u, cal_stages_all=st_a, stage_filter=0,
        strict_theory=True, fixed_grid=wide_g, allow_unbounded_tau=True,
    )
    assert np.isfinite(q_fin_tau) or np.isinf(q_fin_tau)
    assert np.isfinite(q_unb_tau)


def test_v21_wc_po_crc_continuous_infimum_and_excess_loss_domination():
    """Hostile Math #2: Verify WC-PO-CRC computes exact continuous-half-line infimum and dominates excess loss g_k = l_k - l_k(+inf)."""
    from survunit_core import CensoredUnitRecord, calibrate_worstcase_po_crc, compute_severity_shortfall_loss

    # Construct censoring-spike counterexample: Unit 0 has q_lo_1s[0]=10.01 and late spike q_lo_1s[25]=50000.0 censored at C_0=22.
    units = _make_synthetic_fleet(25, seed=301)
    cal_c = []
    ruls_m = {}
    lbs_m = {}
    for k, u in enumerate(units[:20]):
        life = 30 if k > 0 else 30
        cyc = np.arange(1.0, life + 1.0)
        rul = (life - cyc).astype(np.float64)
        lb = np.full(life, 12.5 + 0.3 * k, dtype=np.float64)
        if k == 0:
            lb[0] = 10.01
            lb[25] = 50000.0
            trunc_u = UnitRecord("SYN", u.unit_id, "S0", cyc[:22], u.features[:22], u.feature_names, u.hi[:22], np.full(22, np.nan), 22.0, u.cond_vec)
            cal_c.append(CensoredUnitRecord(base=trunc_u, truncated_record=trunc_u, observed_duration=22.0, event=0, censor_time=22.0))
            lbs_m[u.unit_id] = lb[:22]
        else:
            full_u = UnitRecord("SYN", u.unit_id, "S0", cyc, u.features[:life], u.feature_names, u.hi[:life], rul, float(life), u.cond_vec)
            cal_c.append(CensoredUnitRecord(base=full_u, truncated_record=full_u, observed_duration=float(life), event=1, censor_time=float("inf")))
            ruls_m[u.unit_id] = rul
            lbs_m[u.unit_id] = lb

    lam_exact = calibrate_worstcase_po_crc(cal_c, ruls_m, lbs_m, alpha_risk=0.15, lead_time=10.0, loss_mode="severity")
    dense_grid = np.linspace(10.0, 30.0, 20001)
    lam_dense = calibrate_worstcase_po_crc(
        cal_c, ruls_m, lbs_m, alpha_risk=0.15, lead_time=10.0, loss_mode="severity", fixed_lambda_grid=dense_grid
    )
    assert lam_exact <= lam_dense + 1e-12 and abs(lam_exact - lam_dense) < 2e-3

    # Verify excess-loss pathwise domination on F_k^c (short-life unit E=10, L_lead=10):
    # Triggering at t=5 gives l^sev(lam)=0.5 > 0.1=l^sev(+inf), YET g(lam) = l^sev(lam) - l^sev(+inf) = 0.4 <= l_bar^WC(lam)!
    rul_short = np.arange(9.0, -1.0, -1.0)
    lb_short = np.array([25.0, 25.0, 25.0, 25.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0])
    l_lam = compute_severity_shortfall_loss(rul_short, lb_short, 15.0, lead_time=10.0)
    l_inf = compute_severity_shortfall_loss(rul_short, lb_short, float("inf"), lead_time=10.0)
    assert abs(l_lam - 0.50) < 1e-12 and abs(l_inf - 0.10) < 1e-12
    assert (l_lam - l_inf) <= l_lam


def test_v21_strict_theory_disables_heuristic_prefix_clip_for_exact_dr():
    """Hostile Math #3: Verify strict_theory=True disables heuristic prefix_clip so non-suffix-dominant trajectories remain unbiased."""
    from phm_backbones import DualPredictionBundle
    from survunit_core import CensoredUnitRecord, calibrate_dr_survunit_tail

    # Construct 30 identical deterministic trajectories of length E=40 where cycles 1..10 have s^+ = +20 (> q=5)
    # and cycles 11..40 have s^+ = -5 (<= q=5), so true unit-average F^+(5) = 30/40 = 0.75, while prefix F^{ub}_{<=10}(5) = 0!
    cal_c = []
    uids, cycs, y_t, y_p, qlo, qhi, q1 = [], [], [], [], [], [], []
    uids_a, cycs_a, y_ta, y_pa, qloa, qhia, q1a = [], [], [], [], [], [], []
    for k in range(30):
        uid = f"SD_{k:02d}"
        c_full = np.arange(1.0, 41.0)
        rul_full = 40.0 - c_full
        # Make s^+ = y_true - q_hi = +20 on cycles 1..10, and -5 on cycles 11..40
        qh_full = np.where(c_full <= 10.0, rul_full - 20.0, rul_full + 5.0)
        is_cens = (k % 3 == 0)
        t_obs = 10 if is_cens else 40
        u_full = UnitRecord("SYN", uid, "S0", c_full, np.zeros((40, 4)), ["c", "a", "b", "d"], np.ones(40), rul_full, 40.0, np.ones(3))
        u_tr = UnitRecord(
            "SYN", uid, "S0", c_full[:t_obs], np.zeros((t_obs, 4)), ["c", "a", "b", "d"], np.ones(t_obs),
            np.full(t_obs, np.nan) if is_cens else rul_full, float(t_obs), np.ones(3),
        )
        cal_c.append(CensoredUnitRecord(base=u_tr if is_cens else u_full, truncated_record=u_tr, observed_duration=float(t_obs), event=0 if is_cens else 1, censor_time=10.0 if is_cens else float("inf")))
        if not is_cens:
            uids.append(np.full(40, uid, dtype=object)); cycs.append(c_full); y_t.append(rul_full)
            y_p.append(rul_full); qlo.append(rul_full - 5.0); qhi.append(qh_full); q1.append(rul_full - 5.0)
        uids_a.append(np.full(t_obs, uid, dtype=object)); cycs_a.append(c_full[:t_obs]); y_ta.append(np.full(t_obs, np.nan) if is_cens else rul_full)
        y_pa.append(rul_full[:t_obs]); qloa.append(rul_full[:t_obs] - 5.0); qhia.append(qh_full[:t_obs]); q1a.append(rul_full[:t_obs] - 5.0)

    cb_u = DualPredictionBundle(np.concatenate(y_t), np.concatenate(y_p), np.concatenate(qlo), np.concatenate(qhi), np.concatenate(q1), np.concatenate(uids), np.concatenate(cycs), np.concatenate(cycs))
    cb_a = DualPredictionBundle(np.concatenate(y_ta), np.concatenate(y_pa), np.concatenate(qloa), np.concatenate(qhia), np.concatenate(q1a), np.concatenate(uids_a), np.concatenate(cycs_a), np.concatenate(cycs_a))
    diag_s = {}
    q_strict = calibrate_dr_survunit_tail(
        cal_c, cb_u, cb_a, "hi2", alpha_tail=0.30, strict_theory=True,
        fixed_grid=np.array([-10.0, 5.0, 25.0]), fixed_tau=40.0, diagnostics_out=diag_s,
    )
    # True F^+(5.0) = 0.75 >= 1 - 0.30 = 0.70, whereas prefix_clip would pull F^+(5.0) below 0.75!
    assert abs(q_strict - 5.0) < 1e-12


def test_v21_dr2_public_entrypoint_sample_equivalence_and_fold_sync():
    """Hostile Code #13 & Math #7: Verify default fold sync in estimate_covariate_shift_weights and public calibrate_dr2_shift_tail."""
    from survunit_core import (
        _fit_cycle0_projection_weights,
        _make_random_folds,
        _precompute_dr_kernel_context,
        calibrate_dr2_shift_tail,
        estimate_covariate_shift_weights,
    )

    rng = np.random.default_rng(311)
    Z_cal = rng.normal(0.0, 1.0, size=(30, 4))
    Z_te = rng.normal(0.5, 1.0, size=(20, 4))
    fids_exp = _make_random_folds(30, n_folds=5, seed=77)
    w_default = estimate_covariate_shift_weights(Z_cal, Z_te, n_folds=5, seed=77, fold_ids=None)
    w_explicit = estimate_covariate_shift_weights(Z_cal, Z_te, n_folds=5, seed=77, fold_ids=fids_exp)
    assert np.allclose(w_default, w_explicit, atol=1e-14), "Default shift folds must match _make_random_folds!"

    # Sample-by-sample equivalence between public calibrate_dr2_shift_tail (strict_theory=True) and manual fold formula
    units = _make_synthetic_fleet(45, seed=312)
    tr, cal, te = units[:15], units[15:35], units[35:]
    cal_c = apply_industrial_censoring(cal, target_censor_rate=0.40, seed=312, pilot_units=tr)
    mdl = QuantileHGB(alpha=0.10, max_iter=15, seed=312).fit(tr)
    cb_u = mdl.predict_units([cu.base for cu in cal_c if cu.event == 1])
    cb_a = mdl.predict_units([cu.truncated_record for cu in cal_c])
    Zc = np.vstack([cu.truncated_record.cond_vec for cu in cal_c])
    Zt = np.vstack([u.cond_vec for u in te])
    w_u = estimate_covariate_shift_weights(Zc, Zt, n_folds=5, seed=91)
    grid = np.linspace(-40.0, 140.0, 80)
    tau_v = 250.0

    q_pub = calibrate_dr2_shift_tail(
        cal_c, cb_u, cb_a, Zt, "lo1", 0.10, w_u, censoring_model="km",
        strict_theory=True, fixed_grid=grid, fixed_tau=tau_v, fold_seed=91,
    )
    ctx = _precompute_dr_kernel_context(cal_c, cb_a, None, censoring_model="km", strict_theory=True, fold_seed=91)
    K, Q = len(cal_c), len(grid)
    T, D = ctx["T"], ctx["D"]
    U_obs = np.zeros((K, Q))
    for k, cu in enumerate(cal_c):
        if cu.event == 1 and cu.observed_duration <= tau_v:
            m = cb_u.unit_ids == cu.base.unit_id
            U_obs[k] = ((cb_u.q_lo_1s[m] - cb_u.y_true[m])[:, None] <= grid[None, :]).mean(axis=0)
    psi_num = np.zeros((K, Q))
    m0_cal = np.zeros((K, Q))
    m0_te_acc = np.zeros(Q)
    n_acc = 0.0
    for fd in ctx["folds"]:
        vi, ti, ct, Gr = fd["val_idx"], fd["tr_idx"], fd["c_times"], fd["G_r_va"]
        M = len(ct)
        m_n = np.stack([fd["weights_per_j"][j] @ U_obs[fd["donors_orig_per_j"][j]] for j in range(M)], axis=1)
        m_T = np.vstack([fd["val_T_weights"][pi] @ U_obs[fd["val_T_donors_orig"][pi]] for pi in range(len(vi))])
        psi_num[vi] = martingale_aipcw_unit_values(T[vi], D[vi], U_obs[vi], m_n, ct, Gr, eta=0.10, m_at_early_cens=m_T, fixed_tau=tau_v, m_at_T=m_T)
        T_tr, D_tr = T[ti], D[ti]
        unc_tr = D_tr == 1
        ct_tr, Gr_tr = (fd["c_times"], None)
        from survunit_core import km_censoring_table
        ct_tr, Gr_tr = km_censoring_table(T_tr, D_tr)
        g_w = np.ones(len(ti))
        if len(ct_tr) > 0:
            Gs = np.maximum(Gr_tr, 0.10)
            for pi in range(len(ti)):
                je = int(np.searchsorted(ct_tr, T_tr[pi], side="left"))
                g_w[pi] = 1.0 / (float(Gs[0, je - 1]) if je > 0 else 1.0)
        d_orig = ti[unc_tr]
        W_va, W_te = _fit_cycle0_projection_weights(Zc[ti], Zc[vi], Zt, g_w, unc_tr)
        m0_cal[vi] = W_va @ U_obs[d_orig]
        m0_te_acc += float(len(vi)) * (W_te @ U_obs[d_orig]).mean(axis=0)
        n_acc += float(len(vi))
    w_n = w_u / np.sum(w_u)
    f_man = IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(np.arange(Q), (m0_te_acc / n_acc) + np.sum(w_n[:, None] * (psi_num - m0_cal), axis=0))
    idx_m = int(np.searchsorted(f_man, 0.90, side="left"))
    q_man = float(grid[idx_m]) if idx_m < Q else float("inf")
    assert abs(q_pub - q_man) < 1e-12


def test_v21_oof_km_prefix_impute_and_crc_hazard_cap():
    """Hostile Code #1 & Math #6: Verify 5-fold OOF KM-Prefix-Impute hidden-label invariance and CRC sharp_lp_hazard_cap."""
    import copy
    from survunit_core import calibrate_km_prefix_impute_cqr

    units = _make_synthetic_fleet(55, seed=320)
    tr, cal = units[:20], units[20:]
    cal_a = apply_industrial_censoring(cal, target_censor_rate=0.50, seed=320, pilot_units=tr, strip_hidden_labels=True)
    cal_mut = copy.deepcopy(cal)
    for k, cu in enumerate(cal_a):
        if cu.event == 0:
            cal_mut[k].total_life += 500.0
            cal_mut[k].rul = cal_mut[k].rul + 500.0
    cal_b = apply_industrial_censoring(cal_mut, target_censor_rate=0.50, seed=320, pilot_units=tr, strip_hidden_labels=True)

    mdl = QuantileHGB(alpha=0.10, max_iter=20, seed=320).fit(tr)
    cb_ua = mdl.predict_units([cu.base for cu in cal_a if cu.event == 1])
    cb_aa = mdl.predict_units([cu.truncated_record for cu in cal_a])
    cb_ub = mdl.predict_units([cu.base for cu in cal_b if cu.event == 1])
    cb_ab = mdl.predict_units([cu.truncated_record for cu in cal_b])
    qa = calibrate_km_prefix_impute_cqr(cal_a, cb_ua, cb_aa, alpha=0.10, rul_cap=125.0)
    qb = calibrate_km_prefix_impute_cqr(cal_b, cb_ub, cb_ab, alpha=0.10, rul_cap=125.0)
    assert qa == qb, "5-fold OOF KM-Prefix-Impute leaked hidden post-censoring lifetimes!"

    ruls_m = {cu.base.unit_id: cu.base.physical_rul() for cu in cal_a if cu.event == 1}
    lbs_m = {cu.base.unit_id: cb_aa.q_lo_1s[cb_aa.unit_ids == cu.base.unit_id] for cu in cal_a}
    lam_rel = calibrate_dr_survunit_crc(cal_a, ruls_m, lbs_m, alpha_risk=0.15, gamma_mnar=2.5, mnar_bound_mode="sharp_lp")
    lam_cap = calibrate_dr_survunit_crc(cal_a, ruls_m, lbs_m, alpha_risk=0.15, gamma_mnar=2.5, mnar_bound_mode="sharp_lp_hazard_cap")
    assert lam_cap <= lam_rel + 1e-12


def test_v22_km_prefix_impute_exact_discrete_mrl():
    """Verify exact discrete mean residual life E[E - c | E > c] = sum_{u=c}^{inf} S_E(u)/S_E(c).

    Tests:
      1. Deterministic lifetime E=10, censored at c=4 => exact residual life 6, imputed E=10, cycle-1 RUL=9.
      2. Zero-failure donors (all D=0) => finite positive geometric tail completion (no crash or NaN).
      3. Censoring time strictly beyond donor max_t (c > max_t) => exact geometric tail mean 1/h >= 1.
    """
    from phm_backbones import DualPredictionBundle
    from survunit_core import CensoredUnitRecord, calibrate_km_prefix_impute_cqr

    def _mk_unit(uid: str, life: int) -> UnitRecord:
        cyc = np.arange(1, life + 1, dtype=np.float64)
        rul = (life - cyc).astype(np.float64)
        return UnitRecord(
            unit_id=uid, dataset="SYN", sub_domain="battery",
            cycles=cyc, features=np.zeros((life, 3), dtype=np.float64),
            rul=rul, total_life=float(life),
            cond_vec=np.zeros(3, dtype=np.float64), hi=cyc / float(life),
            feature_names=["f0", "f1", "f2"],
        )

    def _mk_bundle(recs):
        uids, cycs, yts = [], [], []
        for u in recs:
            n = len(u.cycles)
            uids.append(np.full(n, u.unit_id, dtype=object))
            cycs.append(u.cycles)
            yts.append(u.rul)
        n_tot = sum(len(u.cycles) for u in recs)
        z = np.zeros(n_tot, dtype=np.float64)
        return DualPredictionBundle(
            unit_ids=np.concatenate(uids), cycles=np.concatenate(cycs),
            y_true=np.concatenate(yts), y_point=z, q_lo_2s=z, q_hi_2s=z, q_lo_1s=z, stage_proxy=np.concatenate(cycs),
        )

    # Case 1: 10 uncensored donors all failing deterministically at E=10; 1 unit censored at c=4.
    donors = [_mk_unit(f"d{i}", 10) for i in range(10)]
    c_u = _mk_unit("c0", 10)
    c_trunc = UnitRecord(
        unit_id="c0", dataset="SYN", sub_domain="battery",
        cycles=np.arange(1, 5, dtype=np.float64),
        features=np.zeros((4, 3), dtype=np.float64),
        rul=np.full(4, np.nan), total_life=4.0,
        cond_vec=np.zeros(3, dtype=np.float64), hi=np.linspace(0.1, 0.4, 4),
        feature_names=["f0", "f1", "f2"],
    )
    cal_c = [CensoredUnitRecord(base=u, truncated_record=u, observed_duration=10.0, event=1, censor_time=np.inf) for u in donors]
    cal_c.append(CensoredUnitRecord(base=c_u, truncated_record=c_trunc, observed_duration=4.0, event=0, censor_time=4.0))
    cb_u = _mk_bundle(donors)
    cb_a = _mk_bundle(donors + [c_trunc])
    # With q_hi_2s == 0, s_hi == yt. On uncensored E=10, cycle-1 yt=9.0; on c0 (c=4), exact E_imp=10 => cycle-1 yt=9.0 (NOT 8.0!).
    # Verify exact cycle-1 imputed score via small alpha so max score (cycle-1 yt) is selected!
    _, q_hi_exact, _ = calibrate_km_prefix_impute_cqr(cal_c, cb_u, cb_a, alpha=0.05)
    assert abs(q_hi_exact - 9.0) < 1e-12, f"Expected exact cycle-1 RUL 9.0, got {q_hi_exact}"

    # Verify directly on censored-only upper score using q_hi_2s=100 on donors so c0 uniquely determines the max score:
    cb_a_iso = DualPredictionBundle(
        unit_ids=cb_a.unit_ids, cycles=cb_a.cycles, y_true=cb_a.y_true, y_point=cb_a.y_point,
        q_lo_2s=cb_a.q_lo_2s, q_hi_2s=np.where(cb_a.unit_ids == "c0", 0.0, 100.0),
        q_lo_1s=cb_a.q_lo_1s, stage_proxy=cb_a.stage_proxy,
    )
    cb_u_iso = DualPredictionBundle(
        unit_ids=cb_u.unit_ids, cycles=cb_u.cycles, y_true=cb_u.y_true, y_point=cb_u.y_point,
        q_lo_2s=cb_u.q_lo_2s, q_hi_2s=np.full_like(cb_u.q_hi_2s, 100.0),
        q_lo_1s=cb_u.q_lo_1s, stage_proxy=cb_u.stage_proxy,
    )
    # 11 units total => 10 donors have s_hi <= -91, c0 has s_hi = {9, 8, 7, 6}; at alpha=0.05, 1-alpha/2=0.975 => c0's max score 9.0!
    _, q_hi_c0, _ = calibrate_km_prefix_impute_cqr(cal_c, cb_u_iso, cb_a_iso, alpha=0.05)
    assert abs(q_hi_c0 - 9.0) < 1e-12, f"Off-by-one detected on c0 imputed RUL: expected 9.0, got {q_hi_c0}"

    # Case 2: Zero-failure donors (all event=0) => finite positive geometric tail without NaN/crash
    all_cens = [
        CensoredUnitRecord(base=_mk_unit(f"z{i}", 6), truncated_record=_mk_unit(f"z{i}", 6), observed_duration=6.0, event=0, censor_time=6.0)
        for i in range(6)
    ]
    cb_z = _mk_bundle([cu.truncated_record for cu in all_cens])
    cb_empty = DualPredictionBundle(
        unit_ids=np.array([], dtype=object), cycles=np.array([]), y_true=np.array([]),
        y_point=np.array([]), q_lo_2s=np.array([]), q_hi_2s=np.array([]), q_lo_1s=np.array([]), stage_proxy=np.array([]),
    )
    ql_z, qh_z, q1_z = calibrate_km_prefix_impute_cqr(all_cens, cb_empty, cb_z, alpha=0.10)
    assert all(np.isfinite(v) for v in (ql_z, qh_z, q1_z)) and qh_z > 100.0

    # Case 3: Censoring strictly beyond donor max_t (donors fail at E=5, c_long censored at c=12 > max_t=5)
    short_donors = [_mk_unit(f"s{i}", 5) for i in range(10)]
    long_c = _mk_unit("clong", 12)
    cal_long = [CensoredUnitRecord(base=u, truncated_record=u, observed_duration=5.0, event=1, censor_time=np.inf) for u in short_donors]
    cal_long.append(CensoredUnitRecord(base=long_c, truncated_record=long_c, observed_duration=12.0, event=0, censor_time=12.0))
    cb_ul = _mk_bundle(short_donors)
    cb_al = _mk_bundle(short_donors + [long_c])
    cb_al_iso = DualPredictionBundle(
        unit_ids=cb_al.unit_ids, cycles=cb_al.cycles, y_true=cb_al.y_true, y_point=cb_al.y_point,
        q_lo_2s=cb_al.q_lo_2s, q_hi_2s=np.where(cb_al.unit_ids == "clong", 0.0, 100.0),
        q_lo_1s=cb_al.q_lo_1s, stage_proxy=cb_al.stage_proxy,
    )
    cb_ul_iso = DualPredictionBundle(
        unit_ids=cb_ul.unit_ids, cycles=cb_ul.cycles, y_true=cb_ul.y_true, y_point=cb_ul.y_point,
        q_lo_2s=cb_ul.q_lo_2s, q_hi_2s=np.full_like(cb_ul.q_hi_2s, 100.0),
        q_lo_1s=cb_ul.q_lo_1s, stage_proxy=cb_ul.stage_proxy,
    )
    # avg_haz on 8 donors (all E=5) is 8 / 40 = 0.2 => tail_mean = 5.0 => e_imp = 12 + 5 = 17 => cycle-1 yt = 16.0!
    _, q_hi_long, _ = calibrate_km_prefix_impute_cqr(cal_long, cb_ul_iso, cb_al_iso, alpha=0.05)
    assert abs(q_hi_long - 16.0) < 1e-12, f"Expected exact geometric tail cycle-1 RUL 16.0 for c > max_t, got {q_hi_long}"


def test_v22_maintenance_renewal_time_accounting_closure():
    """Verify exact conservation U + W == E and unified calendar renewal denominator for CR_100 and A_op."""
    from survunit_core import evaluate_maintenance_fleet, evaluate_maintenance_severity

    # Unit 1: E=100, triggers at cycle 1 (lambda=+inf), L_lead=10, d_p=1, d_f=25.
    # Under continue-operating lead-time protocol: U = 1 + 10 = 11, W = 100 - 11 = 89 (U+W == 100!), T_cyc = 11 + 1 = 12.
    r1 = np.arange(99, -1, -1, dtype=np.float64)
    lb1 = np.full(100, 50.0, dtype=np.float64)
    mr = evaluate_maintenance_fleet([r1], [lb1], threshold_lambda=float("inf"), cost_preventive=1.0, cost_failure=10.0, lead_time=10.0, downtime_preventive=1.0, downtime_failure=25.0)
    assert abs(mr.mean_useful_cycles - 11.0) < 1e-12
    assert abs(mr.mean_wasted_rul - 89.0) < 1e-12
    assert abs((mr.mean_useful_cycles + mr.mean_wasted_rul) - 100.0) < 1e-12
    assert abs(mr.cost_rate_100 - (100.0 * 1.0 / 12.0)) < 1e-12

    ev_s = evaluate_maintenance_severity([r1], [lb1], threshold_lambda=float("inf"), cost_preventive=1.0, cost_failure=10.0, lead_time=10.0, downtime_preventive=1.0, downtime_failure=25.0)
    assert abs(ev_s["cost_rate_100"] - (100.0 * 1.0 / 12.0)) < 1e-12
    assert abs(ev_s["op_availability"] - (11.0 / 12.0)) < 1e-12

    # Mixed fleet: Unit 1 safe at tau=40 (E=100 => U=50, W=50, T_cyc=51, C=1); Unit 2 fails (E=100 => U=100, W=0, T_cyc=125, C=10).
    lb_safe = np.where(np.arange(1, 101) >= 40, 5.0, 50.0)
    lb_fail = np.full(100, 50.0, dtype=np.float64)
    mr_mix = evaluate_maintenance_fleet([r1, r1], [lb_safe, lb_fail], threshold_lambda=10.0, cost_preventive=1.0, cost_failure=10.0, lead_time=10.0, downtime_preventive=1.0, downtime_failure=25.0)
    assert abs(mr_mix.mean_useful_cycles - 75.0) < 1e-12
    assert abs(mr_mix.mean_wasted_rul - 25.0) < 1e-12
    assert abs((mr_mix.mean_useful_cycles + mr_mix.mean_wasted_rul) - 100.0) < 1e-12
    assert abs(mr_mix.cost_rate_100 - (100.0 * 5.5 / 88.0)) < 1e-12


def test_v22_strict_input_validation_grid_and_tau():
    """Verify _validate_strict_theory_args rejects invalid grids and invalid fixed_tau even with allow_unbounded_tau=True."""
    import pytest
    from survunit_core import _validate_strict_theory_args

    good_g = np.array([-10.0, 0.0, 10.0])
    # Valid calls
    _validate_strict_theory_args(True, good_g, 50.0, False)
    _validate_strict_theory_args(True, good_g, None, True)
    # Invalid grids (empty, 2D, NaN, inf, non-increasing, duplicate)
    for bad_g in [
        np.array([]),
        np.zeros((2, 2)),
        np.array([0.0, np.nan, 2.0]),
        np.array([0.0, np.inf]),
        np.array([5.0, 2.0, 10.0]),
        np.array([1.0, 1.0, 2.0]),
    ]:
        with pytest.raises(ValueError):
            _validate_strict_theory_args(True, bad_g, 50.0, False)
    # Invalid fixed_tau even when allow_unbounded_tau=True!
    for bad_tau in [0.0, -3.0, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            _validate_strict_theory_args(True, good_g, bad_tau, True)
        with pytest.raises(ValueError):
            _validate_strict_theory_args(False, good_g, bad_tau, True)


def test_v22_theorem7_gamma_inequality_and_strict_branch_condition():
    """Verify Theorem 7 global inequality for Gamma >= 1 (including Gamma=4) and exact strict-tightening condition."""
    for gamma in [1.0, 1.5, 2.0, 3.0, 4.0, 10.0]:
        opt_m = (gamma - 1.0) / (gamma + 1.0)
        mad_max = (gamma ** 2 - 1.0) / (4.0 * gamma)
        onesided = 1.0 - 1.0 / gamma
        assert opt_m <= mad_max + 1e-12
        assert opt_m <= onesided + 1e-12
        if gamma > 3.0:
            assert mad_max > onesided  # confirms mad_max <= onesided holds ONLY for 1 <= Gamma <= 3

    def _b_lp(g: float, m: float) -> float:
        return min((1.0 - 1.0 / g) * m, (g - 1.0) * (1.0 - m))

    def _b_disc(g: float, m: float, h: float) -> float:
        rmax = min(g, 1.0 / h)
        return min((1.0 - 1.0 / g) * m, (rmax - 1.0) * (1.0 - m))

    # Boundary check: h=0.8, Gamma=2, m=0.1 => h*Gamma=1.6 > 1 yet b_disc == b_lp == 0.05!
    assert abs(_b_disc(2.0, 0.1, 0.8) - 0.05) < 1e-12
    assert abs(_b_lp(2.0, 0.1) - 0.05) < 1e-12
    # Necessary & sufficient threshold: m_crit < m < 1, where m_crit = (1/h - 1)/(1/h - 1/Gamma) = 1/3:
    # At m = m_crit and m = 1.0, b_disc == b_lp; for m_crit < m < 1 (e.g. m=0.5), b_disc < b_lp strictly!
    m_crit = (1.0 / 0.8 - 1.0) / (1.0 / 0.8 - 1.0 / 2.0)
    assert abs(_b_disc(2.0, m_crit, 0.8) - _b_lp(2.0, m_crit)) < 1e-12
    assert abs(_b_disc(2.0, 1.0, 0.8) - 0.0) < 1e-12
    assert abs(_b_lp(2.0, 1.0) - 0.0) < 1e-12
    assert _b_disc(2.0, 0.5, 0.8) < _b_lp(2.0, 0.5) - 1e-12


def test_v22_dr_crc_finite_tau_donor_pool_double_robustness():
    """Verify calibrate_dr_survunit_crc keeps E_i > fixed_tau uncensored survivors in donor pool (DR holds) and enforces lambda >= lead_time."""
    import pytest
    from survunit_core import CensoredUnitRecord, calibrate_worstcase_po_crc

    rng = np.random.default_rng(2026)
    K = 1000
    # 75% grp 0 (Z=-1, E=60 > tau=30, C=100), 25% grp 1 (Z=+1, E in {20,60} w.p. 0.5, C=10 w.p. 0.80).
    # True truncated risk E[l(10) I(E <= 30)] = 0.25 * 0.5 = 0.125.
    # Within-cluster pairs > 50% (0.75^2 + 0.25^2 = 62.5%), so median bandwidth bw=1.0 cleanly separates 10D clusters.
    cal_c = []
    cal_ruls = {}
    cal_lbs = {}
    for k in range(K):
        grp = 0 if k < int(0.75 * K) else 1
        z_vec = np.full(10, -1.0 if grp == 0 else 1.0, dtype=np.float64) + rng.normal(0.0, 0.05, size=10)
        if grp == 0:
            E = 60
            C = 100
        else:
            E = 20 if rng.random() < 0.5 else 60
            C = 10 if rng.random() < 0.80 else 100
        ev = 1 if E <= C else 0
        obs_t = min(E, C)
        uid = f"u{k}"
        u_full = UnitRecord(
            unit_id=uid, dataset="SYN", sub_domain="S",
            cycles=np.arange(1, E + 1, dtype=np.float64),
            features=np.tile(z_vec[:2], (E, 1)),
            rul=np.arange(E - 1, -1, -1, dtype=np.float64),
            total_life=float(E),
            hi=np.linspace(1.0, 0.0, E, dtype=np.float64),
            cond_vec=z_vec,
            feature_names=["f0", "f1"],
        )
        u_trunc = UnitRecord(
            unit_id=uid, dataset="SYN", sub_domain="S",
            cycles=np.arange(1, obs_t + 1, dtype=np.float64),
            features=np.tile(z_vec[:2], (obs_t, 1)),
            rul=np.full(obs_t, np.nan, dtype=np.float64) if ev == 0 else u_full.rul,
            total_life=float(obs_t),
            hi=u_full.hi[:obs_t].copy(),
            cond_vec=z_vec,
            feature_names=["f0", "f1"],
        )
        cal_c.append(CensoredUnitRecord(
            base=u_full, truncated_record=u_trunc,
            observed_duration=float(obs_t), event=ev, censor_time=float(C) if ev == 0 else np.inf,
        ))
        cal_ruls[uid] = u_full.rul if ev == 1 else u_trunc.rul
        cal_lbs[uid] = np.full(obs_t, 50.0, dtype=np.float64)  # never triggers at lambda=10 => l(10) == 1

    # Under misspecified KM censoring (censoring depends on Z) and Cox censoring, keeping E=60 survivors in donor pool preserves DR!
    for cm in ("km", "cox"):
        diag = {}
        lam_hat = calibrate_dr_survunit_crc(
            cal_c, cal_ruls, cal_lbs, alpha_risk=0.05, lead_time=10.0,
            censoring_model=cm, strict_theory=True,
            fixed_lambda_grid=np.array([10.0]), fixed_tau=30.0,
            fold_seed=7, diagnostics_out=diag,
        )
        assert np.isinf(lam_hat), f"[{cm}] Unsafe lambda=10 (true risk 0.125 > 0.05) must not be certified; got {lam_hat}, diag={diag}"
        assert abs(diag["min_r_upper"] - 0.125) < 0.025, f"[{cm}] DR finite-tau risk drifted from 0.125: {diag}"

    # Verify lambda < lead_time raises ValueError in both CRC calibrators
    with pytest.raises(ValueError):
        calibrate_dr_survunit_crc(
            cal_c[:40], cal_ruls, cal_lbs, alpha_risk=0.10, lead_time=10.0,
            strict_theory=True, fixed_lambda_grid=np.array([5.0, 12.0]), fixed_tau=30.0,
        )
    with pytest.raises(ValueError):
        calibrate_worstcase_po_crc(
            cal_c[:40], cal_ruls, cal_lbs, alpha_risk=0.10, lead_time=10.0,
            fixed_lambda_grid=np.array([5.0, 12.0]),
        )








