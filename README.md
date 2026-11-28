# DR-SurvUnit-PHM: Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance

Official companion repository for the manuscript:

> **Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance for Right-Censored Degradation Systems**  
> **Delin Bao**  
> School of Mathematics and Statistics, Yunnan University, Kunming 650500, China  
> Contact: `delinbao@stu.ynu.edu.cn`

---

## Core Innovations

Operational prognostics and health management (PHM) fleets violate two central assumptions of standard conformal prediction: (i) longitudinal measurements are serially correlated within assets rather than cycle-exchangeable, and (ii) $30\%$--$70\%$ of field assets are right-censored prior to failure. This repository implements **DR-SurvUnit-CP** and **DR-SurvUnit-CRC**:

1. **Exact Discrete-Time Martingale AIPCW (`martingale_aipcw_unit_values`):** Retains all $K$ historical units (both run-to-failure and right-censored) via a cross-fitted censoring-martingale influence function satisfying exact telescoping ($\psi^{\mathrm{DR}}_k(1; \hat{G}, 1) \equiv 1$ to machine precision $\sim 10^{-15}$).
2. **Double Robustness & Semiparametric Efficiency (Theorem 3):** Supports both nonparametric Kaplan--Meier and semi-parametric $L_2$-regularized Cox proportional hazards censoring models (`CoxCensoringModel`), leave-one-unit-out $\mathcal{F}_{u^-}$-predictable trajectory-conditioned kernel augmentation, exact capped upper-tail trajectory bounds ($Y_{k,t} \ge \min(u - t, R_{\max})$), full-fleet Ratio-AIPCW causal life-stage shrinkage, and $L_\infty$-contractive PAV isotonic projection. Guarantees $o(K^{-1/2})$ second-order Neyman-orthogonal nuisance error and strict variance reduction over pure IPCW.
3. **Partial-Observability Doubly-Robust Maintenance Control (`DR-SurvUnit-CRC`, Theorem 4):** Exploits the $\mathcal{F}_u$-predictable event $\{\tau_k(\lambda) \le u - L_{\mathrm{lead}}\}$ on which censored units safely triggered preventive replacement prior to censoring ($\ell_k(\lambda)=0$ deterministically), enforcing fleet-wide unplanned failure risk bounds $\alpha_{\mathrm{risk}}$ while cutting wasted asset life.

---

## Verified Benchmark Highlights

Evaluated across **8 real-world benchmarks** (383 lithium-ion battery cells across MIT, HUST, TJU, XJTU; 1,416 NASA C-MAPSS turbofan engines including all 707 official right-censored test engines), **4 PHM backbones** (Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn), and censoring rates up to **70%**:

- **Heavy 60% Censoring (8 benchmarks $\times$ 5 seeds):** DR-SurvUnit-CP reduces strictly proper two-sided Winkler Score by **22.2%** vs. CC-Unit-CQR (`695.3 -> 541.1`) and **20.9%** vs. pure IPCW-SurvUnit (`683.6 -> 541.1`, paired Wilcoxon $p = 2.1\times 10^{-4}$), and achieves the lowest one-sided Pinball Loss (`11.74`, $p < 10^{-5}$).
- **Extreme 60%--70% Covariate-Dependent Censoring:** DR-SurvUnit-Cox / KM slashes Winkler Score by **19.3%--28.7%** over CC-Unit-CQR and IPCW-Cox while achieving the lowest Pinball Loss (`11.10` at 60%, `12.36` at 70%).
- **2×2 Double-Robustness Misspecification Study (100 Monte Carlo trials, 55% censoring):** Recovers nominal 90% coverage whenever *either* $\hat{G}$ or $\hat{m}$ is correct (`0.8930`, `0.9042`, `0.9023`) while cutting coverage variance by **25.5%** relative to well-specified pure IPCW.
- **4-Backbone Sweep:** Lowest Winkler Score on **4/4** backbones across battery fleets and **3/4** backbones on official 707-engine NASA C-MAPSS (with lowest Pinball Loss on the 4th).
- **Closed-Loop Maintenance & Latency:** Strictly enforces $\text{Failure Rate} \le \alpha_{\mathrm{risk}}$ across $0\%$--$60\%$ censoring, cuts wasted RUL by up to **36.3%** vs. CC-Unit-CRC at $\alpha_{\mathrm{risk}}=0.10$, and deploys online in **$0.05\,\mu\text{s}$/cycle** on a single CPU.

---

## Repository Structure

```text
SurvUnit-PHM/
├── src/
│   ├── survunit_core.py               # KM/Cox censoring, Martingale AIPCW, DR-SurvUnit-CP & DR-SurvUnit-CRC
│   ├── phm_backbones.py               # Quantile-HGB, Deep-Ensemble-MLP, 1D-CNN-GRU, BiLSTM-Attn
│   └── data_loader.py                 # Loaders for MIT, HUST, TJU, XJTU & NASA C-MAPSS FD001-FD004
├── scripts/
│   ├── run_survunit_main.py           # Exp 1: 8 datasets x 4 censoring rates (0-60%) x 5 seeds (160 folds)
│   ├── run_survunit_deep_and_cases.py # Exp 2: Official C-MAPSS & Battery 4-backbones, 70% Cox, 2x2 DR, ablations
│   └── plot_and_tables_v4.py          # Generates all publication-grade vector PDF figures & booktabs tables
├── tests/
│   └── test_survunit.py               # 9 unit & Monte Carlo verification tests (Theorems 1-4 + 4 backbones)
├── results/                           # Complete verified v4 benchmark CSVs and case study JSON
├── requirements.txt
└── LICENSE                            # MIT License
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all 9 mathematical & end-to-end verification tests
pytest -v tests/test_survunit.py

# 2. Regenerate all figures & LaTeX tables from included verified results
python scripts/plot_and_tables_v4.py

# 3. (Optional) Re-run full experiments after placing raw datasets under data/raw/
python scripts/run_survunit_main.py
python scripts/run_survunit_deep_and_cases.py
```

---

## License

Released under the [MIT License](LICENSE).
