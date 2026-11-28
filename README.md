# DR-SurvUnit-PHM: Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance

Official companion repository for the manuscript:

> **Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance for Right-Censored Degradation Systems**  
> **Delin Bao**  
> School of Mathematics and Statistics, Yunnan University, Kunming 650500, China  
> Contact: `delinbao@stu.ynu.edu.cn`

---

## Core Innovations (v5 — Submission-Ready Release)

Operational prognostics and health management (PHM) fleets violate two central assumptions of standard conformal prediction: (i) longitudinal measurements are serially correlated within assets rather than cycle-exchangeable, and (ii) 30%–70% of field assets are right-censored prior to failure. This repository implements **DR-SurvUnit-CP** and **DR-SurvUnit-CRC**:

1. **Strict 5-Fold Cross-Fitted Martingale AIPCW (`martingale_aipcw_unit_values`):** Retains all $K$ historical units (both run-to-failure and right-censored) via a strictly out-of-fold cross-fitted censoring-martingale influence function where *both* nuisance models $(\hat{G}^{(-v)}, \hat{m}^{(-v)})$ are fitted strictly on $\mathcal{I}_{-v}$, satisfying exact telescoping ($\psi^{\mathrm{DR}}_k(1; \hat{G}, 1) \equiv 1$ to $\sim 10^{-15}$) and deterministic boundedness $|\psi^{\mathrm{DR}}_k| \le 2\eta^{-1}$.
2. **Double Robustness, Finite-Sample Concentration, and Semiparametric Efficiency (Theorem 3):** Supports nonparametric Kaplan–Meier and PCA-compressed $L_2$-regularized Cox proportional hazards censoring (`CoxCensoringModel`), out-of-fold $\mathcal{F}_{u^-}$-predictable trajectory-conditioned kernels, exact prefix-suffix convex upper-tail bounds ($\hat{\omega}_k \min(\hat{m}^{+,(-v)}_k, \bar{F}^{\mathrm{ub}}_{k,\le t}) + (1-\hat{\omega}_k)\hat{m}^{+,(-v)}_k$), full-fleet Ratio-AIPCW causal life-stage shrinkage ($\kappa=12$), and $L_\infty$-contractive PAV isotonic projection.
3. **Zero-Snooping Partial-Observability Maintenance Control (`DR-SurvUnit-CRC`, Theorem 4):** Calibrates the replacement trigger directly on fixed training-stage lower quantile trajectories $\hat{q}^{\mathrm{lo,1s}}_{k,t}$ (zero calibration snooping), leverages the $\mathcal{F}_u$-predictable event $\{\tau_k(\lambda) \le u - L_{\mathrm{lead}}\}$ and partial-observability effective sample size $K_{\mathrm{obs}}(\lambda) = K_u + \sum_{\Delta_k=0}\mathbb{I}\{\tau_k(\lambda)\le C_k-L_{\mathrm{lead}}\}$ to eliminate small-sample cycle-1 replacement degeneracy, and minimizes the standard reliability-engineering Renewal-Reward Lifecycle Cost Rate ($\mathrm{CR}_{100}$).

---

## Verified Benchmark Highlights (v5)

Evaluated across **8 real-world benchmarks** (383 lithium-ion battery cells across MIT, HUST, TJU, XJTU; 1,416 NASA C-MAPSS turbofan engines including all 707 official right-censored test engines), **4 PHM backbones** (Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn), **7 calibration baselines** (including Candès et al. 2023 `CSA-Cutoff`), strong covariate censoring up to **70%**, and an **informative state-dependent censoring stress test**:

- **Heavy 40%–60% Censoring (8 benchmarks $\times$ 5 seeds):** Strict 5-fold cross-fitted `DR-SurvUnit-CP` achieves exact 0.899 coverage at 40% censoring and reduces strictly proper two-sided Winkler Score by **18.2%** vs. `CC-Unit-CQR` (`695.3 -> 568.7`), **16.8%** vs. `IPCW-SurvUnit` (`683.6 -> 568.7`), and **13.0%** vs. `CSA-Cutoff` (`654.0 -> 568.7`) at 60% censoring (paired Wilcoxon $p < 10^{-5}$ across $N=80$ folds), winning **7/8** engineering fleets and achieving the lowest one-sided Pinball Loss (`11.23` at 40%, `11.79` at 60%).
- **Zero-Snooping Maintenance & Renewal-Reward Cost Rate $\mathrm{CR}_{100}$:** At $\alpha_{\mathrm{risk}}=0.05$, `CC-Unit-CRC` and `IPCW-SurvUnit-CRC` collapse to day-1 replacement under 20%–60% censoring ($\mathrm{CR}_{100}=12.83 / 25.23 / 72.40$), whereas `DR-SurvUnit-CRC` stays non-degenerate ($\mathrm{CR}_{100}=0.54 / 0.65 / 0.80$, **-95.8% to -98.9%**, failure rate $\le 2.2\%$). At $\alpha_{\mathrm{risk}}=0.10$, `DR-SurvUnit-CRC` achieves a **4/4 clean sweep** of $\mathrm{CR}_{100}$ across 0%–60% censoring (`0.55 / 0.55 / 0.57 / 0.61`) while cutting wasted RUL by **26.7%–46.0%**.
- **Strong Covariate Censoring (40%–70%) & Informative Censoring Stress Test:** PCA-compressed `DR-SurvUnit-Cox` beats `DR-SurvUnit-KM` in **4/4 regimes** (`379.5 vs 390.8` at Cov-40%, `480.0 vs 504.6` at Cov-60%, `593.3 vs 597.6` at Cov-70%, and `394.9` with exact `0.901` coverage under informative state-dependent censoring violating Assumption 2).
- **2×2 Double-Robustness Misspecification Study (100 trials, 55% censoring):** Recovers nominal 90% coverage whenever *either* $\hat{G}$ or $\hat{m}$ is correct (`0.8930`, `0.9042`, `0.9023`) while cutting coverage variance by **25.5%** relative to well-specified pure IPCW.
- **4-Backbone Sweep & Real-Time Deployment:** **4/4** Winkler sweep across battery fleets (`-7.8%` to `-9.5%` vs. IPCW), lowest Winkler on Q-HGB (`77.7`) and 1D-CNN-GRU (`70.9`) on official 707-engine NASA C-MAPSS, and **$0.05\,\mu\text{s}$/cycle** online deployment on a single CPU.

---

## Repository Structure

```text
SurvUnit-PHM/
├── src/
│   ├── survunit_core.py               # 5-fold cross-fitted KM/PCA-Cox, Martingale AIPCW, CSA-Cutoff, DR-CP & DR-CRC
│   ├── phm_backbones.py               # Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn
│   └── data_loader.py                 # Loaders for MIT, HUST, TJU, XJTU & NASA C-MAPSS FD001-FD004
├── scripts/
│   ├── run_survunit_main.py           # Exp 1: 8 datasets x 4 censoring rates (0-60%) x 5 seeds (160 folds)
│   ├── run_survunit_deep_and_cases.py # Exp 2: 4-backbones, Cov-40/60/70% + Inf-40%, 2x2 DR, ablations
│   └── plot_and_tables_v4.py          # Generates all publication-grade vector PDF figures & booktabs tables
├── tests/
│   └── test_survunit.py               # 11 mathematical & end-to-end verification tests (Theorems 1-4 + 4 backbones)
├── results/                           # Complete verified v5 benchmark CSVs (5,786 rows, 0 NaNs) & case study JSON
├── requirements.txt
└── LICENSE                            # MIT License
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all 11 mathematical & end-to-end verification tests
pytest -v tests/test_survunit.py

# 2. Regenerate all figures & LaTeX tables from included verified v5 results
python scripts/plot_and_tables_v4.py

# 3. (Optional) Re-run full experiments after placing raw datasets under data/raw/
python scripts/run_survunit_main.py
python scripts/run_survunit_deep_and_cases.py
```

---

## License

Released under the [MIT License](LICENSE).
