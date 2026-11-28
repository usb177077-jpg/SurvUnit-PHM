# DR-SurvUnit-PHM: Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance

Official companion repository for the manuscript:

> **Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance for Right-Censored Degradation Systems**  
> **Delin Bao**  
> School of Mathematics and Statistics, Yunnan University, Kunming 650500, China  
> Contact: `delinbao@stu.ynu.edu.cn`

---

## Core Innovations (v6 — CAR & Full-Fleet Submission Release)

Operational prognostics and health management (PHM) fleets violate two central assumptions of standard conformal prediction: (i) longitudinal measurements are serially correlated within assets rather than cycle-exchangeable, and (ii) 30%–70% of field assets are right-censored prior to failure—often dynamically triggered by deteriorating online health indicators. This repository implements **DR-SurvUnit-CP** and **DR-SurvUnit-CRC**:

1. **Strict 5-Fold Cross-Fitted Martingale AIPCW under Longitudinal CAR (`martingale_aipcw_unit_values`):** Retains all $K$ historical units (both run-to-failure and right-censored) under generalized Sequential Ignorability / Coarsening at Random ($d\Lambda^*_C(u \mid \mathcal{F}_{k,u^-}, E_k, \mathbf{X}_k) = d\Lambda^*_C(u \mid \mathcal{F}_{k,u^-})$). Both nuisance models $(\hat{G}^{(-v)}, \hat{m}^{(-v)})$ are strictly out-of-fold cross-fitted, satisfying exact discrete telescoping ($\psi^{\mathrm{DR}}_k(1; \hat{G}, 1) \equiv 1$ to $\sim 10^{-15}$) and deterministic boundedness $|\psi^{\mathrm{DR}}_k| \le 2\eta^{-1}$.
2. **Three Censoring Backends — KM, PCA-Cox, and Time-Varying Causal-Health CAR Cox (`DynamicCoxCensoringModel`):** Supports nonparametric Kaplan–Meier, PCA-compressed $L_2$-regularized static Cox PH (`CoxCensoringModel`), and an analytic-gradient **time-varying causal-health Cox model** (`DynamicCoxCensoringModel`, fitting in `3.7–7.3 ms`) conditioned on strictly causal online health states $\Phi_k(t_{(j)})$, alongside prefix-constrained upper-tail bounds ($Y^{\min}_{k,t}(u)=\min(u-t, R_{\max})$), full-fleet Ratio-AIPCW causal life-stage shrinkage ($\kappa=12$), and $L_\infty$-contractive PAV isotonic projection.
3. **Zero-Snooping Full-Fleet Maintenance Control (`DR-SurvUnit-CRC`, Theorem 4):** Calibrates the replacement trigger directly on fixed training-stage lower quantile trajectories $\hat{q}^{\mathrm{lo,1s}}_{k,t}$ (zero calibration snooping), leverages the $\mathcal{F}_u$-predictable partial-observability event $\{\tau_k(\lambda) \le u - L_{\mathrm{lead}}\} \implies \ell_k(\lambda)=0$, retains all $K$ exchangeable units via cross-fitted martingale AIPCW to eliminate small-sample cycle-1 replacement degeneracy, and minimizes the standard reliability-engineering Renewal-Reward Lifecycle Cost Rate ($\mathrm{CR}_{100}$).

---

## Verified Benchmark Highlights (v6)

Evaluated across **8 real-world benchmarks** (383 lithium-ion battery cells across MIT, HUST, TJU, XJTU; 1,416 NASA C-MAPSS turbofan engines including all 707 official right-censored test engines), **4 PHM backbones** (Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn), **9 calibration baselines** (including Candès et al. 2023 `CSA-Cutoff`), static covariate censoring up to **70%**, **dynamic health-triggered CAR censoring (40%–60%)**, and an **unobservable MNAR informative censoring stress test**:

- **Heavy 40%–60% Censoring (8 benchmarks $\times$ 5 seeds):** Strict 5-fold cross-fitted `DR-SurvUnit-CP` achieves exact 0.899 coverage at 40% censoring and reduces strictly proper two-sided Winkler Score by **18.2%** vs. `CC-Unit-CQR` (`695.3 -> 568.7`), **16.8%** vs. `IPCW-SurvUnit` (`683.6 -> 568.7`), and **13.0%** vs. `CSA-Cutoff` (`654.0 -> 568.7`) at 60% censoring (paired Wilcoxon $p < 10^{-5}$ across $N=80$ folds), winning **7/8** engineering fleets and achieving the lowest one-sided Pinball Loss (`11.23` at 40%, `11.79` at 60%).
- **Dynamic Health-Triggered CAR & MNAR Stress Tests (8 benchmarks $\times$ 3 seeds):** Under dynamic condition-based pull-off (`CAR-60%`), `DR-SurvUnit-DynCox` achieves the **lowest Winkler Score of all 7 methods (`428.1`)** with tight `0.914` coverage (`-15.3%` vs. CC `505.2`, `-11.2%` vs. IPCW-Cox `482.0`, `-9.4%` vs. Pooled-CQR `472.6`, `-3.7%` vs. static DR-Cox `444.8`). Under unobservable MNAR informative censoring (`Inf-40%`), `DR-SurvUnit-DynCox` again achieves the **lowest Winkler Score of all 7 methods (`382.9`)** (`-13.7%` vs. IPCW-Cox `443.5`, `-7.6%` vs. CC `414.1`). Under static covariate censoring (`Cov-40/60/70%`), `DR-SurvUnit-Cox` beats `DR-SurvUnit-KM` in **3/3** regimes (`480.0` overall lowest at 60%).
- **Zero-Snooping Maintenance & Renewal-Reward Cost Rate $\mathrm{CR}_{100}$:** At $\alpha_{\mathrm{risk}}=0.05$, `DR-SurvUnit-CRC` achieves a **3/3 sweep across all censored regimes** (`CR_100 = 0.51 / 0.57 / 0.60`, beating even `Pooled-CQR` `0.64 / 0.58 / 0.61` and slashing `CR_100` by **96.1%–99.2%** vs. day-1-degenerate CC/IPCW `12.83 / 25.23 / 72.40`, with failure rates `2.7%–4.0% <= 5%` and wasted RUL cut by up to **77.5%**). At $\alpha_{\mathrm{risk}}=0.10$, `DR-SurvUnit-CRC` keeps failure rates strictly $\le 6.8\%$ and achieves the **lowest wasted RUL of all risk-compliant policies across every censored level** (`47.1 / 47.5 / 65.7`).
- **2×2 Double-Robustness Misspecification Study (100 trials, 55% censoring):** Recovers nominal 90% coverage whenever *either* $\hat{G}$ or $\hat{m}$ is correct (`0.8930`, `0.9042`, `0.9023`) while cutting coverage variance by **25.5%** relative to well-specified pure IPCW.
- **4-Backbone Sweep & Real-Time Deployment:** **4/4** Winkler sweep across battery fleets (`-7.8%` to `-9.5%` vs. IPCW), lowest Winkler on Q-HGB (`77.7`) and 1D-CNN-GRU (`70.9`) on official 707-engine NASA C-MAPSS, `3.7–7.3 ms` `DynCox` fitting, and **$0.05\,\mu\text{s}$/cycle** online deployment on a single CPU.

---

## Repository Structure

```text
SurvUnit-PHM/
├── src/
│   ├── survunit_core.py               # 5-fold KM/PCA-Cox/CAR DynCox, Martingale AIPCW, CSA-Cutoff, DR-CP & DR-CRC
│   ├── phm_backbones.py               # Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn
│   └── data_loader.py                 # Loaders for MIT, HUST, TJU, XJTU & NASA C-MAPSS FD001-FD004
├── scripts/
│   ├── run_survunit_main.py           # Exp 1: 8 datasets x 4 censoring rates (0-60%) x 5 seeds (160 folds)
│   ├── run_survunit_deep_and_cases.py # Exp 2: 4-backbones, Cov-40/60/70% + CAR-40/60% + Inf-40%, 2x2 DR, ablations
│   └── plot_and_tables_v4.py          # Generates all publication-grade vector PDF figures & booktabs tables
├── tests/
│   └── test_survunit.py               # 12 mathematical & end-to-end verification tests (Theorems 1-4 + CAR + 4 backbones)
├── results/                           # Complete verified v6 benchmark CSVs (6,146 rows, 0 NaNs) & case study JSON
├── requirements.txt
└── LICENSE                            # MIT License
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all 12 mathematical & end-to-end verification tests
pytest -v tests/test_survunit.py

# 2. Regenerate all figures & LaTeX tables from included verified v6 results
python scripts/plot_and_tables_v4.py

# 3. (Optional) Re-run full experiments after placing raw datasets under data/raw/
python scripts/run_survunit_main.py
python scripts/run_survunit_deep_and_cases.py
```

---

## License

Released under the [MIT License](LICENSE).
