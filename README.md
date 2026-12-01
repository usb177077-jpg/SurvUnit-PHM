# SurvUnit-PHM: Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance for Right-Censored Degradation Systems

Companion software and reproducible benchmark archive (`v22.7`) for:

> **Delin Bao**, *"Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance for Right-Censored Degradation Systems"*, targeting *Reliability Engineering & System Safety* (Elsevier).

---

## Overview & Key Capabilities

Field prognostics and health management (PHM) repositories exhibit intra-asset serial dependence and 30%–70% right-censoring. **SurvUnit-PHM** exploits two strictly observable pre-censoring signals on censored calibration units ($\Delta_k = 0$)—observable sensor prefixes ($Y_{k,t} \ge \min(C_k - t, R_{\max})$) and observable safe replacement triggers ($\tau_k(\lambda) \le C_k - L_{\mathrm{lead}}$)—while explicitly separating exact finite-sample guarantees from doubly-robust approximations:

- **Exact Discrete Tied-Time Risk Sets & Strictly Causal `DynCox`**: Kaplan–Meier, $L_2$-regularized Breslow Cox PH (PCA-compressed when $n<150$), and time-varying causal-health `DynCox` censoring models use the exact discrete risk set $Y^C_k(t) = \mathbb{I}\{T_k > t \lor (T_k = t, \Delta_k = 0)\}$, scale and index dynamic covariates strictly on causal pre-jump cycles ($\le \min(T_k, \max_j t_{(j)})$) even on post-burn-in filtered slices, and evaluate out-of-fold outcome models $\hat{m}^{(-v)}_k(T_k)$ directly at each censored unit's actual censoring time $T_k$.
- **Side-by-Side `strict_theory=True` vs. `strict_theory=False` Execution Modes**:
  - `strict_theory=True` (**Strict Theory Mode**): Enforces explicit 1D finite strictly increasing `fixed_grid` and positive finite `fixed_tau` (validated whenever passed, even with `allow_unbounded_tau=True`) across all public entrypoints (rejecting invalid grids, non-finite/non-positive `fixed_tau`, and mismatched cached `_ctx`), data-independent random $V=5$ folds, `prefix_clip=False`, `tail_pi=False`, and exact empty-set fallback $\inf\emptyset = +\infty$.
  - `strict_theory=False` (**Practical Finite-Fallback Mode**): $(\Delta_k, T_k)$-stratified folds, predictable observed-prefix constraint, optimistic boundary Tail-PI envelope, and finite grid fallback.
- **Dual Partial-Observability Maintenance Controllers (Unified Continue-Operating Renewal Accounting on Uncapped Physical RUL)**:
  - `calibrate_worstcase_po_crc` (**WC-PO-CRC**): Evaluates the exact continuous half-line infimum over $[L_{\mathrm{lead}}, \infty)$ via observed jump candidates to guarantee exact finite-sample marginal truncated risk control ($\le \alpha_{\mathrm{risk}}$ on $\{E_{K+1} - 1 \ge L_{\mathrm{lead}}\}$) and unconditional risk $\le \alpha_{\mathrm{risk}} + \mathbb{E}[\ell_{K+1}(+\infty)]$ under exchangeable units without CAR or positivity assumptions.
  - `calibrate_dr_survunit_crc` (**DR-SurvUnit-CRC**): Cross-fitted martingale AIPCW maintenance rule for binary failure and continuous $[0, 1]$ shortfall severity losses (`inf(emptyset) = +inf` cycle-1 retirement), evaluated under exact physical time conservation $U_k + W_k \equiv E_k$ ($U_k = \tau_k + L_{\mathrm{lead}}$ on safe replacement, $U_k = E_k$ on failure) and unified calendar renewal cycle $T^{\mathrm{cyc}}_k = U_k + d_k$ for both $\mathrm{CR}_{100}$ and $A_{\mathrm{op}}$.
- **Self-Contained Extensions**:
  - Unnormalized-ratio doubly-orthogonal covariate shift (`calibrate_dr2_shift_stage_cp`, `calibrate_dr2_shift_tail`) validated on an exact 4-corner discrete bounded oracle and disjoint target adaptation pools on post-burn-in cycles $t \ge 10$ with cycle-aligned health indicators.
  - Conservative longitudinal MNAR sensitivity upper bound built from single-step Fréchet–Hoeffding LP $b_{\mathrm{LP}}(\Gamma, m) = \min\{(1-\Gamma^{-1})m, (\Gamma-1)(1-m)\}$ and discrete-hazard-capped $b^*_{\mathrm{disc}}(\Gamma, m, h^{\mathrm{obs}})$ (`calibrate_gamma_robust_dr`), decoupled pure-IPCW vs. AIPCW point estimators, leak-free analytical-oracle evaluation, and predetermined integer-milestone survival landmarks (`calibrate_dr_survunit_landmark`).
- **Leakage-Audited Protocols**:
  - Pilot-frozen censoring (`apply_industrial_censoring(..., pilot_units=tr_units, pilot_seed=seed, strip_hidden_labels=True)`), masking all unobserved post-censoring RULs to `NaN`.
  - Two-stage physically file-isolated pre-truncated NASA C-MAPSS loaders (`load_cmapss_native_calibration_only`, `load_cmapss_official_unlabeled`, and `attach_cmapss_isolated_eval_labels`), never opening `RUL_FD*.txt` during Stage 1 calibration and archiving full 64-character per-file SHA-256 digests (`sha256_train`, `sha256_test`, `sha256_rul`).
  - Author-implemented same-information `KM-Prefix-Impute` baseline (`calibrate_km_prefix_impute_cqr`) using event-count-adaptive out-of-fold Kaplan–Meier ($V = \min(5, \max(2, K_u))$ for $K \ge 4$, full-sample fallback for $K < 4$), computing exact discrete tail-sum MRL $\sum_{u=c}^{t_{\max}-1}\hat{S}_E(u)/\hat{S}_E(c)$ plus geometric tail completion whenever $c < t_{\max}$ and $\hat{S}_E(c) > 10^{-12}$, and falling back to average-hazard geometric residual mean whenever $c \ge t_{\max}$ or $\hat{S}_E(c) \le 10^{-12}$, alongside internal `Matched-PAV-IPCW` ($G=3, \hat{m}\equiv 0$) comparator across all tables and figures.

---

## Standalone Reproducibility (Zero External Path Dependency)

```text
SurvUnit-PHM/
├── src/
│   ├── data_loader.py          # 8-fleet loader (capped + uncapped physical RUL, isolated C-MAPSS)
│   ├── phm_backbones.py        # QuantileHGB, DeepEnsembleMLP, CNNGRUQuantile, BiLSTMQuantile
│   └── survunit_core.py        # Core DR-SurvUnit-CP/Band, WC-PO-CRC, DR-CRC, DR2-Shift, MNAR LP
├── tests/
│   └── test_survunit.py        # 56 automated unit tests (tied-time KM/Cox, exact MRL, renewal closure, finite-tau DR-CRC, strict guards, Theorem 7)
├── scripts/
│   ├── run_v19_part1_core_and_strict.py       # Pilot-frozen main benchmark, matched ablation, bands, CRC
│   ├── run_v19_part2_native_and_appendices.py # Isolated native C-MAPSS, exact 2x2 shift, leak-free MNAR
│   ├── run_v19_part3_backbones_and_runtime.py # 4-backbone isolated evaluation & verified 3-stage latency
│   ├── plot_and_tables_v19.py                 # Standalone generator: results/ -> paper_outputs/{tables,figures}/
│   └── make_graphical_abstract.py             # Standalone generator: results/ -> paper_outputs/Graphical_Abstract*
└── results/
    └── v19_*.csv               # Verified benchmark archives (15 CSV files, zero duplicate rows)
```

### 1. Run Full Unit Test Suite (`56/56` tests, no external data required)
```bash
PYTHONPATH=src pytest tests/test_survunit.py -v
```

### 2. Regenerate All 12 Automated LaTeX Tables & 4 Vector Figures from `results/` in Any Clean Clone
```bash
python scripts/plot_and_tables_v19.py
python scripts/make_graphical_abstract.py
```

### 3. Re-Run Full Raw-Data Benchmark Suite (Point `SURVUNIT_DATA_ROOT` to Raw Datasets)
```bash
SURVUNIT_DATA_ROOT=/path/to/raw_datasets python scripts/run_v19_part1_core_and_strict.py --workers 16
SURVUNIT_DATA_ROOT=/path/to/raw_datasets python scripts/run_v19_part2_native_and_appendices.py all --workers 16
SURVUNIT_DATA_ROOT=/path/to/raw_datasets python scripts/run_v19_part3_backbones_and_runtime.py all --workers 16
```

## License

MIT License.
