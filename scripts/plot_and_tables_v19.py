"""Master LaTeX Table & Vector Figure Generator for SurvUnit-PHM.

Auto-detects standalone companion repository (`results/` -> `paper_outputs/{tables,figures}/`)
or parent workspace layout. Environment overrides:
`SURVUNIT_RESULTS_DIR`, `SURVUNIT_TABLES_DIR`, `SURVUNIT_FIGURES_DIR`.
"""
from __future__ import annotations

import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_OUTER = os.path.abspath(os.path.join(_REPO, ".."))
if os.path.isdir(os.path.join(_REPO, "src")) and os.path.isdir(os.path.join(_REPO, "results")):
    _DEF_CSV = os.path.join(_REPO, "results")
    _DEF_TAB = os.path.join(_REPO, "paper_outputs", "tables")
    _DEF_FIG = os.path.join(_REPO, "paper_outputs", "figures")
else:
    _cand_csv = sorted(glob.glob(os.path.join(_OUTER, "*", "survunit_v5")))
    _cand_tab = sorted(glob.glob(os.path.join(_OUTER, "*", "tables_v4")))
    _cand_fig = sorted(glob.glob(os.path.join(_OUTER, "*", "figures_v4")))
    _DEF_CSV = _cand_csv[0] if _cand_csv else os.path.join(_REPO, "results")
    _DEF_TAB = _cand_tab[0] if _cand_tab else os.path.join(_REPO, "paper_outputs", "tables")
    _DEF_FIG = _cand_fig[0] if _cand_fig else os.path.join(_REPO, "paper_outputs", "figures")

CSV_DIR = os.environ.get("SURVUNIT_RESULTS_DIR", _DEF_CSV)
TAB_DIR = os.environ.get("SURVUNIT_TABLES_DIR", _DEF_TAB)
FIG_DIR = os.environ.get("SURVUNIT_FIGURES_DIR", _DEF_FIG)
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

BAT_DS = ["MIT", "HUST", "TJU", "XJTU"]
ENG_DS = ["FD001", "FD002", "FD003", "FD004"]
ALL_DS = BAT_DS + ENG_DS


def _seed_sd(df: pd.DataFrame, col: str) -> float:
    s_means = df.groupby("seed")[col].mean().dropna()
    return float(s_means.std(ddof=1)) if len(s_means) > 1 else float("nan")


def build_tab_main_censoring(df_cal: pd.DataFrame):
    methods_order = [
        ("Native-Quantile", "Native-Quantile"),
        ("Pooled-CQR", "Pooled-CQR~\\cite{romano2019conformalized}"),
        ("CC-Unit-CQR", "CC-Unit-CQR~\\cite{dunn2023distribution}"),
        ("Cell-Weighted-CP", "Cell-Weighted-CP~\\cite{kalam2026cellweighted}"),
        ("Sim-CP", "Sim-CP~\\cite{busico2027similarity}"),
        ("KM-Prefix-Impute", "KM-Prefix-Impute (Obs.-Prefix)"),
        ("CSA-Cutoff", "CSA-Cutoff (Oracle-$C_k$)~\\cite{candes2023conformalized}"),
        ("Adaptive-CSA", "Adaptive-CSA (Oracle-$C_k$)~\\cite{gui2024conformalized}"),
        ("IPCW-SurvUnit", "IPCW-SurvUnit (Abl.)"),
        ("Matched-PAV-IPCW", "Matched-PAV-IPCW ($G=3, \\hat{m}\\equiv 0$)"),
        ("DR-Strict-Global", "DR-Strict-Global (Thm.~\\ref{thm:dr_cp})"),
        ("DR-Strict-Stage", "DR-Strict-Stage (Cor.~\\ref{cor:stage_ratio})"),
        ("DR-SurvUnit-Global", "DR-SurvUnit-Global (Practical)"),
        ("DR-SurvUnit-CP", "DR-SurvUnit-CP (Practical)"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{0.84}\selectfont\renewcommand{\arraystretch}{0.68}",
        r"\caption{Pilot-frozen right-censoring benchmark across all eight fleets ($\times 5$ seeds, $160$ splits; nominal $1-\alpha=0.90$). $\mathrm{NW}$ and $\mathrm{NP}$ normalize by training mean life $\bar{E}_{\mathrm{train}}$. For \emph{DR-Strict}, \emph{Fin.\,\%} is the split-averaged share of test units with finite upper bounds ($\inf\emptyset=+\infty$ when the empirical CDF stays below $1-\alpha_{\mathrm{tail}}$); finite $W$ and $\mathrm{NW}$ average over finite-interval units only (selection-conditioned, hence not directly width-comparable to $100\%$-finite methods). Bold marks lowest $100\%$-finite $\mathrm{NW}$ per rate; $\pm\,\mathrm{SD}$ denotes cross-seed partition sensitivity ($\mathrm{ddof}=1$).}",
        r"\label{tab:main_censoring}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r"Target (Realized) & Method & $\mathrm{Cov}_2$ & $q_{10}$ & Fin.\,\% & Bat.\ $W$ & Eng.\ $W$ & Finite $\mathrm{NW} \pm \mathrm{SD}$ & $\mathrm{Cov}_1$ & $\mathrm{NP} \pm \mathrm{SD}$ \\",
        r"\midrule",
    ]
    for ci, c_rate in enumerate([0.0, 0.20, 0.40, 0.60]):
        sub = df_cal[np.isclose(df_cal["censor_rate"], c_rate)]
        real_c = float(sub["realized_cens"].mean()) * 100.0
        c_lbl = f"${int(round(c_rate*100))}\\%$ (${real_c:.1f}\\%$)"
        fin100_nws = {}
        for m_key, _ in methods_order:
            ms = sub[sub["method"] == m_key]
            if float(ms["unit_finite_rate"].mean()) >= 0.999:
                fin100_nws[m_key] = round(float(ms["finite_norm_winkler2"].mean()), 3)
        best_nw = min(fin100_nws.values()) if fin100_nws else 999.0

        for mi, (m_key, m_tex) in enumerate(methods_order):
            ms = sub[sub["method"] == m_key]
            cov2 = float(ms["cov2_unit"].mean())
            q10 = float(ms["cov2_q10"].mean())
            fin_pct = float(ms["unit_finite_rate"].mean()) * 100.0
            w_col = "finite_winkler2" if "finite_winkler2" in ms.columns else "winkler2"
            bat_wink = float(ms[ms["dataset"].isin(BAT_DS)][w_col].replace(np.inf, np.nan).mean())
            eng_wink = float(ms[ms["dataset"].isin(ENG_DS)][w_col].replace(np.inf, np.nan).mean())
            nw_m = float(ms["finite_norm_winkler2"].mean())
            nw_sd = _seed_sd(ms, "finite_norm_winkler2")
            cov1 = float(ms["cov1_unit"].mean())
            np_m = float(ms["norm_pinball1"].mean())
            np_sd = _seed_sd(ms, "norm_pinball1")

            if not np.isfinite(nw_m):
                nw_str = "---"
            elif not np.isfinite(nw_sd):
                nw_str = f"{nw_m:.3f} (1 seed)"
            else:
                nw_str = f"{nw_m:.3f} $\\pm$ {nw_sd:.3f}"
            if fin_pct >= 99.9 and np.isfinite(nw_m) and abs(round(nw_m, 3) - best_nw) < 1e-9:
                nw_str = f"\\textbf{{{nw_m:.3f}}} $\\pm$ {nw_sd:.3f}"
            bat_s = f"{bat_wink:.1f}" if np.isfinite(bat_wink) else "---"
            eng_s = f"{eng_wink:.1f}" if np.isfinite(eng_wink) else "---"
            row_prefix = c_lbl if mi == 0 else ""
            lines.append(
                f"{row_prefix} & {m_tex} & {cov2:.3f} & {q10:.3f} & {fin_pct:.1f}\\% & {bat_s} & {eng_s} & {nw_str} & {cov1:.3f} & {np_m:.4f} $\\pm$ {np_sd:.4f} \\\\"
            )
        if ci < 3:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_main_censoring.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_per_dataset_60(df_cal: pd.DataFrame, df_inf: pd.DataFrame):
    c60 = df_cal[np.isclose(df_cal["censor_rate"], 0.60)]
    inf60 = df_inf[(np.isclose(df_inf["censor_rate"], 0.60)) & (df_inf["metric"] == "norm_winkler2")].set_index("baseline")
    methods = [
        ("Native-Quantile", "Native-Quantile"),
        ("Pooled-CQR", "Pooled-CQR"),
        ("CC-Unit-CQR", "CC-Unit-CQR"),
        ("CSA-Cutoff", "CSA-Cutoff (Oracle-$C_k$)"),
        ("Adaptive-CSA", "Adaptive-CSA (Oracle-$C_k$)"),
        ("Cell-Weighted-CP", "Cell-Weighted-CP"),
        ("Sim-CP", "Sim-CP"),
        ("KM-Prefix-Impute", "KM-Prefix-Impute (OOF Prefix)"),
        ("IPCW-SurvUnit", "IPCW-SurvUnit"),
        ("Matched-PAV-IPCW", "Matched-PAV-IPCW ($\\hat{m}\\equiv 0$)"),
        ("DR-SurvUnit-CP", "DR-SurvUnit-CP (Practical)"),
    ]
    piv_nw = c60.groupby(["method", "dataset"])["norm_winkler2"].mean().unstack("dataset")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.92}",
        r"\caption{Per-benchmark $\mathrm{NW}$ at $60\%$ pilot-frozen censoring ($5$-seed means per benchmark; lowest $\mathrm{NW}$ per benchmark is bolded) and dataset-level ($N=8$) statistical inference comparing practical DR-SurvUnit-CP against all eight literature baselines plus the two internal/imputation comparators (OOF KM-Prefix-Impute and Matched-PAV-IPCW $\hat{m}\equiv 0$): overall paired difference $\bar{\Delta}_{\mathrm{NW}}$ (negative favors DR), domain-split differences ($\bar{\Delta}_{\mathrm{Bat}}$ vs.\ $\bar{\Delta}_{\mathrm{Eng}}$), benchmark wins out of $8$, leave-TJU-out mean difference, exact two-sided $2^8=256$ sign-flip $p_{\mathrm{sign}}$, and Holm--Bonferroni $p_{\mathrm{Holm}}$ ($8$-baseline literature family, and $10$-comparator $p_{\mathrm{Holm},10}$ on the two additional rows; expanded $10$-comparator primary $p_{\mathrm{Holm},10}=0.0781$).}",
        r"\label{tab:per_dataset_60}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.9pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lcccccccc|cccccc@{}}",
        r"\toprule",
        r"Method & MIT & HUST & TJU & XJTU & FD001 & FD002 & FD003 & FD004 & $\bar{\Delta}_{\mathrm{NW}}$ & $\bar{\Delta}_{\mathrm{Bat}}/\bar{\Delta}_{\mathrm{Eng}}$ & Wins & Excl.\ TJU & $p_{\mathrm{sign}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    best_per_ds = {ds: round(float(piv_nw.loc[[m for m, _ in methods], ds].min()), 3) for ds in ALL_DS}
    for m_key, m_tex in methods:
        cells = []
        for ds in ALL_DS:
            v = float(piv_nw.loc[m_key, ds])
            cells.append(f"\\textbf{{{v:.3f}}}" if abs(round(v, 3) - best_per_ds[ds]) < 1e-9 else f"{v:.3f}")
        if m_key == "DR-SurvUnit-CP":
            tail_s = "--- & --- & --- & --- & --- & ---"
        else:
            r = inf60.loc[m_key]
            hp = float(r["holm_adjusted_p"])
            tail_s = (
                f"${float(r['paired_diff_mean']):+.3f}$ & "
                f"${float(r['bat_mean_diff']):+.2f}$/${float(r['eng_mean_diff']):+.2f}$ & "
                f"{int(r['ds_wins_of_8'])}/8 & "
                f"${float(r['diff_excluding_TJU']):+.3f}$ & "
                f"{float(r['exact_signflip_p']):.4f} & "
                f"{hp:.4f}"
            )
        lines.append(f"{m_tex} & " + " & ".join(cells) + f" & {tail_s} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_per_dataset_60.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_strict_and_bands(df_band: pd.DataFrame):
    b_order = [
        ("Pooled-CQR", "Pooled-CQR (Cycle-Level)"),
        ("DR-SurvUnit-CP (Cycle-Avg)", "DR-SurvUnit-CP (Cycle-Avg Target)"),
        ("CC-Band", "CC-Band (Complete-Case Supremum)"),
        ("IPCW-Band", "IPCW-Band (Pure IPCW Supremum)"),
        ("DR-Band (Strict Theory)", "DR-Band (Strict Thm.~\\ref{thm:band}: $\\inf\\emptyset=+\\infty$)"),
        ("DR-Band (Finite, No Tail-PI)", "DR-Band (Finite Grid, No Tail-PI)"),
        ("DR-Band (Practical + Tail-PI)", "DR-Band (Finite Grid + Tail-PI)"),
    ]
    piv_ds = df_band.groupby(["method", "dataset"])["sim_cov2"].mean().unstack("dataset")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.96}",
        r"\caption{Simultaneous trajectory-wide coverage ($\forall t \le E_k$, nominal $0.90$) at $60\%$ pilot-frozen censoring across all eight fleets ($\times 5$ seeds, $40$ splits). Panel~A contrasts Strict Mode ($\inf\emptyset=+\infty$ when the empirical supremum-score CDF fails to reach $1-\alpha/2$) against finite-grid modes (for capped C-MAPSS targets $Y\in[0,125]$, truncating $+\infty$ at $R_{\max}=125$ preserves identical coverage while yielding finite intervals). Panel~B reports per-dataset simultaneous two-sided coverage across all eight benchmarks.}",
        r"\label{tab:v19_strict_and_bands}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\emph{Panel A: Fleet-Wide Simultaneous Coverage, Empty-Set Fallback Rate, and Finite Band Width}} \\",
        r"Method & Sim.\ $\mathrm{Cov}_2$ & Sim.\ $\mathrm{Cov}_1$ & Cycle-Avg $\mathrm{Cov}_2$ & Fin.\ Band \% & $+\infty$ Splits \% & Finite Norm.\ Width \\",
        r"\midrule",
    ]
    for m_k, m_t in b_order:
        ms = df_band[df_band["method"] == m_k]
        sc2 = float(ms["sim_cov2"].mean())
        sc1 = float(ms["sim_cov1"].mean())
        ac2 = float(ms["avg_cov2"].mean())
        fbr = float(ms["finite_band_rate"].mean()) * 100.0
        efb = float(ms["empty_fallback_hi2"].mean()) * 100.0
        fnw = float(ms["finite_norm_band_width"].mean())
        fnw_s = f"{fnw:.3f}" if np.isfinite(fnw) else "---"
        lines.append(f"{m_t} & {sc2:.3f} & {sc1:.3f} & {ac2:.3f} & {fbr:.1f}\\% & {efb:.1f}\\% & {fnw_s} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\par\vspace{4pt}",
        r"\setbox1=\hbox{%",
        r"\begin{tabular}{@{}lcccccccc|c@{}}",
        r"\toprule",
        r"\multicolumn{10}{@{}l}{\emph{Panel B: Per-Benchmark Simultaneous Two-Sided Coverage ($\mathrm{Sim.\ Cov}_2$, Nominal $0.90$)}} \\",
        r"Method & MIT & HUST & TJU & XJTU & FD001 & FD002 & FD003 & FD004 & Splits $< 0.90$ \\",
        r"\midrule",
    ]
    for m_k, m_t in [
        ("CC-Band", "CC-Band"),
        ("IPCW-Band", "IPCW-Band"),
        ("DR-Band (Strict Theory)", "DR-Band (Strict Thm.~\\ref{thm:band})"),
        ("DR-Band (Finite, No Tail-PI)", "DR-Band (Finite, No Tail-PI)"),
        ("DR-Band (Practical + Tail-PI)", "DR-Band (Finite + Tail-PI)"),
    ]:
        ms = df_band[df_band["method"] == m_k]
        n_under = int(np.sum(ms["sim_cov2"] < 0.90 - 1e-12))
        vals = " & ".join(f"{float(piv_ds.loc[m_k, ds]):.3f}" for ds in ALL_DS)
        lines.append(f"{m_t} & {vals} & {n_under}/40 \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd1>\textwidth\resizebox{\textwidth}{!}{\box1}\else\box1\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_v19_strict_and_bands.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_native_cmapss(df_nat: pd.DataFrame):
    m_order = [
        ("Native-Quantile", "Native-Quantile"),
        ("Pooled-CQR", "Pooled-CQR~\\cite{romano2019conformalized}"),
        ("CC-Unit-CQR", "CC-Unit-CQR~\\cite{dunn2023distribution}"),
        ("Cell-Weighted-CP", "Cell-Weighted-CP~\\cite{kalam2026cellweighted}"),
        ("Sim-CP", "Sim-CP~\\cite{busico2027similarity}"),
        ("KM-Prefix-Impute", "KM-Prefix-Impute (Obs.-Prefix)"),
        ("IPCW-Cox / Adaptive-CSA", "IPCW-Cox / Adaptive-CSA (Equiv.)"),
        ("DR-SurvUnit-KM", "DR-SurvUnit-KM"),
        ("DR-SurvUnit-Cox", "DR-SurvUnit-Cox"),
        ("DR-SurvUnit-DynCox", "DR-SurvUnit-DynCox"),
    ]
    nat_rate = float(df_nat["native_censor_rate"].mean()) * 100.0
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{0.92}\selectfont\renewcommand{\arraystretch}{0.77}",
        f"\\caption{{Two-stage isolated official pre-truncated NASA C-MAPSS benchmark (FD001--FD004 $\\times 5$ seeds, $20$ splits; {nat_rate:.1f}\\% pre-truncated calibration units; Stage~1 calibrates without opening \\texttt{{RUL\\_FD*.txt}}, and Stage~2 attaches labels post-calibration). Under native truncation ($C_k=+\\infty$ on failed units), Adaptive-CSA and IPCW-Cox are algebraically identical (max diff.\\ $<10^{{-12}}$). Bold marks lowest Winkler score per scope.}}",
        r"\label{tab:v18_native_cmapss}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Final Observed Cycle (Official Test Endpoint)} & \multicolumn{4}{c}{Observed-Prefix Trajectory (All Observed Test Cycles)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Method & $\mathrm{Cov}_2$ & Winkler $\pm$ SD & $\mathrm{Cov}_1$ & Pinball & $\mathrm{Cov}_2$ & Winkler $\pm$ SD & $\mathrm{Cov}_1$ & Pinball \\",
        r"\midrule",
    ]
    best_fw = min(round(float(df_nat[df_nat["method"] == k]["final_winkler"].mean()), 1) for k, _ in m_order)
    best_pw = min(round(float(df_nat[df_nat["method"] == k]["pref_winkler"].mean()), 1) for k, _ in m_order)
    for m_k, m_t in m_order:
        ms = df_nat[df_nat["method"] == m_k]
        fc2 = float(ms["final_cov2"].mean())
        fw = float(ms["final_winkler"].mean())
        fwsd = _seed_sd(ms, "final_winkler")
        fc1 = float(ms["final_cov1"].mean())
        fpb = float(ms["final_pinball"].mean())
        pc2 = float(ms["pref_cov2"].mean())
        pw = float(ms["pref_winkler"].mean())
        pwsd = _seed_sd(ms, "pref_winkler")
        pc1 = float(ms["pref_cov1"].mean())
        ppb = float(ms["pref_pinball"].mean())
        fw_s = f"\\textbf{{{fw:.1f}}} $\\pm$ {fwsd:.1f}" if abs(round(fw, 1) - best_fw) < 1e-9 else f"{fw:.1f} $\\pm$ {fwsd:.1f}"
        pw_s = f"\\textbf{{{pw:.1f}}} $\\pm$ {pwsd:.1f}" if abs(round(pw, 1) - best_pw) < 1e-9 else f"{pw:.1f} $\\pm$ {pwsd:.1f}"
        lines.append(f"{m_t} & {fc2:.3f} & {fw_s} & {fc1:.3f} & {fpb:.2f} & {pc2:.3f} & {pw_s} & {pc1:.3f} & {ppb:.2f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_v18_native_cmapss.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_cov_extreme(df_stress: pd.DataFrame):
    regimes = ["Cov-40%", "Cov-60%", "Cov-70%", "CAR-40%", "CAR-60%", "CompRisk-60%", "Inf-40%"]
    methods = [
        ("Pooled-CQR", "Pooled-CQR"),
        ("CC-Unit-CQR", "CC-Unit-CQR"),
        ("Cell-Weighted-CP", "Cell-Weighted-CP"),
        ("Adaptive-CSA", "Adaptive-CSA (Oracle-$C_k$)"),
        ("Sim-CP", "Sim-CP"),
        ("IPCW-Cox", "IPCW-Cox"),
        ("DR-SurvUnit-KM", "DR-SurvUnit-KM"),
        ("DR-SurvUnit-Cox", "DR-SurvUnit-Cox"),
        ("DR-SurvUnit-DynCox", "DR-SurvUnit-DynCox"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{0.86}\selectfont\renewcommand{\arraystretch}{0.68}",
        r"\caption{Pilot-frozen non-independent censoring stress tests across MIT, TJU, FD002, and FD004 ($\times 5$ seeds, $20$ splits/regime; bold marks lowest $\mathrm{NW}$ per regime). Realized censoring rates fluctuate naturally around pilot targets.}",
        r"\label{tab:cov_extreme}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Regime (Realized) & Method & $\mathrm{Cov}_2$ & $q_{10}$ & $\mathrm{NW} \pm \mathrm{SD}$ & $\mathrm{Cov}_1$ & $\mathrm{NP}$ \\",
        r"\midrule",
    ]
    for ri, reg in enumerate(regimes):
        sr = df_stress[df_stress["regime"] == reg]
        rc = float(sr["realized_cens"].mean()) * 100.0
        rlbl = f"{reg.replace('%', '\\%')} (${rc:.1f}\\%$)"
        best_nw = min(round(float(sr[sr["method"] == k]["norm_winkler2"].mean()), 3) for k, _ in methods)
        for mi, (mk, mt) in enumerate(methods):
            ms = sr[sr["method"] == mk]
            c2 = float(ms["cov2_unit"].mean())
            q10 = float(ms["cov2_q10"].mean())
            nw = float(ms["norm_winkler2"].mean())
            nwsd = _seed_sd(ms, "norm_winkler2")
            c1 = float(ms["cov1_unit"].mean())
            npv = float(ms["norm_pinball1"].mean())
            nws = f"\\textbf{{{nw:.3f}}} $\\pm$ {nwsd:.3f}" if abs(round(nw, 3) - best_nw) < 1e-9 else f"{nw:.3f} $\\pm$ {nwsd:.3f}"
            lines.append(f"{rlbl if mi == 0 else ''} & {mt} & {c2:.3f} & {q10:.3f} & {nws} & {c1:.3f} & {npv:.4f} \\\\")
        if ri < len(regimes) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_cov_extreme.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_ablation_60(df_abl: pd.DataFrame):
    variants = [
        ("0_CC-Asym-Global", "0. Asymmetric Complete-Case ($G=1$, empirical weighted quantile)"),
        ("1_IPCW-Asym-Global", "1a. + KM IPCW Reweighting ($G=1$, empirical weighted quantile)"),
        ("1b_IPCW-MatchedGridPAV-Global", "1b. + Matched Grid/Folds/PAV Zero-Augmentation IPCW ($G=1, \\hat{m}\\equiv 0$)"),
        ("2_DR-Pure-AIPCW-Global", "2. + Cross-Fitted Martingale AIPCW ($G=1$, matched grid/PAV, no prefix/Tail-PI)"),
        ("3_DR-Plus-PrefixClip-Global", "3. + Predictable Prefix Constraint~\\eqref{eq:clip_hi} ($G=1$, no Tail-PI)"),
        ("4_DR-Plus-TailPI-Global", "4. + Optimistic Tail-PI Envelope~\\eqref{eq:pi_tail} ($G=1$, Global DR)"),
        ("5_DR-Full-StageG3", "5. + Shrunk Ratio-AIPCW Stages ($G=3$, Full Practical DR)"),
        ("S1_IPCW-Asym-StageG3", "Stage Pair A1: Empirical Asymmetric IPCW ($G=3$, no PAV/shrinkage)"),
        ("S1b_IPCW-MatchedGridPAV-StageG3", "Stage Pair A2: Matched Grid/Folds/PAV/Shrinkage IPCW ($G=3, \\hat{m}\\equiv 0$)"),
        ("S2_DR-Pure-AIPCW-StageG3", "Stage Pair B: Pure Martingale AIPCW ($G=3$, matched grid/PAV/shrinkage)"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.94}",
        r"\caption{Unconfounded single-factor component ablation at $60\%$ pilot-frozen censoring across all eight fleets ($\times 5$ seeds, $40$ splits). Rows~1b$\to$2 and Stage Pairs~A2$\to$B hold the $240$-point grid, $5$-fold split, PAV projection, finite-sample target, and stage shrinkage identical while toggling strictly $\hat{m}\equiv 0$ vs.\ cross-fitted $\hat{m}^{(-v)}$; Rows~2$\to$3$\to$4$\to$5 then toggle prefix clipping, Tail-PI, and $G=3$ stage adaptation one factor at a time.}",
        r"\label{tab:ablation_60}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Configuration (Single-Factor Step) & $\mathrm{Cov}_2$ & $q_{10}$ & $\mathrm{NW} \pm \mathrm{SD}$ & $\mathrm{Cov}_1$ & $\mathrm{NP} \pm \mathrm{SD}$ \\",
        r"\midrule",
    ]
    for vi, (vk, vt) in enumerate(variants):
        if vi == 7:
            lines.append(r"\midrule")
        ms = df_abl[df_abl["variant"] == vk]
        c2 = float(ms["cov2_unit"].mean())
        q10 = float(ms["cov2_q10"].mean())
        nw = float(ms["norm_winkler2"].mean())
        nwsd = _seed_sd(ms, "norm_winkler2")
        c1 = float(ms["cov1_unit"].mean())
        npv = float(ms["norm_pinball1"].mean())
        npsd = _seed_sd(ms, "norm_pinball1")
        lines.append(f"{vt} & {c2:.3f} & {q10:.3f} & {nw:.3f} $\\pm$ {nwsd:.3f} & {c1:.3f} & {npv:.4f} $\\pm$ {npsd:.4f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_ablation_60.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_tab_maintenance(df_maint: pd.DataFrame, df_sev: pd.DataFrame):
    pol_order = [
        ("Point-Threshold", "Point-Threshold ($\\hat{y}_{k,t} \\le L_{\\mathrm{lead}}$)"),
        ("Native-q10-Policy", "Native-$q_{0.10}$ ($\\hat{q}^{\\mathrm{lo,1s}}_{k,t} \\le L_{\\mathrm{lead}}$)"),
        ("Pooled-CQR-Policy", "Pooled-CQR Trigger"),
        ("CC-Unit-CRC", "CC-Unit-CRC ($\\Delta_k=1$ only)"),
        ("IPCW-SurvUnit-CRC", "IPCW-SurvUnit-CRC ($\\Delta_k=1$ only)"),
        ("WC-PO-CRC", "WC-PO-CRC (Thm.~\\ref{thm:dr_crc}a, Exact FS)"),
        ("DR-SurvUnit-CRC", "DR-SurvUnit-CRC (Thm.~\\ref{thm:dr_crc}b, CAR DR)"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.94}",
        r"\caption{Closed-loop lead-time maintenance ($L_{\mathrm{lead}}=10, C_p=1, C_f=10$) evaluated on \textbf{exact uncapped physical RUL} across all eight fleets ($\times 5$ seeds, $40$ splits per censoring rate) at $\alpha_{\mathrm{risk}}=0.05$. Alongside fleet-mean failure rate, \emph{Splits $>5\%$} and \emph{Worst Split} disclose split-level risk dispersion, while \emph{$+\infty$ \%} and \emph{Act.\ Cyc-1 \%} distinguish $\hat{\lambda}=+\infty$ fallback splits from actual test-unit cycle-1 triggers ($\tau_k(\hat{\lambda})=1$).}",
        r"\label{tab:maintenance}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"Censoring & Policy & Mean Fail & Splits $>5\%$ & Worst Split & $+\infty$ \% & Act.\ Cyc-1 \% & $\mathrm{CR}_{100} \pm \mathrm{SD}$ & Physical Waste \\",
        r"\midrule",
    ]
    m05 = df_maint[np.isclose(df_maint["alpha_risk"], 0.05)]
    for ci, cr in enumerate([0.20, 0.40, 0.60]):
        sc = m05[np.isclose(m05["censor_rate"], cr)]
        clbl = f"${int(round(cr*100))}\\%$"
        for pi, (pk, pt) in enumerate(pol_order):
            ms = sc[sc["policy"] == pk]
            mf = float(ms["failure_rate"].mean()) * 100.0
            n_ex = int(ms["exceeds_target"].sum())
            wf = float(ms["failure_rate"].max()) * 100.0
            inf_p = float(ms["is_cycle1_inf"].mean()) * 100.0
            act_c1 = float(ms["actual_cycle1_rate"].mean()) * 100.0
            cr100 = float(ms["cost_rate_100"].mean())
            crsd = _seed_sd(ms, "cost_rate_100")
            wst = float(ms["mean_wasted_rul"].mean())
            lines.append(
                f"{clbl if pi == 0 else ''} & {pt} & {mf:.2f}\\% & {n_ex}/40 & {wf:.1f}\\% & {inf_p:.1f}\\% & {act_c1:.1f}\\% & {cr100:.2f} $\\pm$ {crsd:.2f} & {wst:.1f} \\\\"
            )
        if ci < 2:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_maintenance.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    sev_order = [
        ("Point-Threshold", "Point-Threshold"),
        ("Pooled-CQR-Policy", "Pooled-CQR Trigger"),
        ("CC-CRC-Sev", "CC-CRC-Sev ($\\Delta_k=1$ only)"),
        ("IPCW-CRC-Sev", "IPCW-CRC-Sev ($\\Delta_k=1$ only)"),
        ("WC-PO-CRC-Sev", "WC-PO-CRC-Sev (Thm.~\\ref{thm:dr_crc}a, Exact FS)"),
        ("DR-CRC-Binary", "DR-SurvUnit-CRC (Binary Loss)"),
        ("DR-SurvUnit-CRC-Sev", "DR-SurvUnit-CRC-Sev (Shortfall Loss)"),
    ]
    slines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.95}",
        r"\caption{Continuous lead-time shortfall severity maintenance control ($\ell^{\mathrm{sev}}_k(\lambda) \in [0, 1]$) at $60\%$ pilot-frozen censoring across all eight fleets ($\times 5$ seeds, $40$ splits; uncapped physical RUL). Explicitly reports split-level target exceedances and worst-split severity alongside fleet means.}",
        r"\label{tab:v18_continuous_crc}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"Target $\alpha_{\mathrm{sev}}$ & Policy & Mean Sev & Splits $>\alpha_{\mathrm{sev}}$ & Worst Split Sev & Catastrophic \% & $\mathrm{CR}_{100}$ & Physical Waste & $A_{\mathrm{op}}$ \\",
        r"\midrule",
    ]
    for ai, a_sev in enumerate([0.05, 0.03]):
        sa = df_sev[np.isclose(df_sev["alpha_sev"], a_sev)]
        albl = f"${a_sev:.2f}$"
        for pi, (pk, pt) in enumerate(sev_order):
            ms = sa[sa["policy"] == pk]
            msev = float(ms["severity_loss"].mean())
            nex = int(ms["exceeds_target"].sum())
            wsev = float(ms["severity_loss"].max())
            cat = float(ms["catastrophic_rate"].mean()) * 100.0
            cr100 = float(ms["cost_rate_100"].mean())
            wst = float(ms["mean_wasted_rul"].mean())
            aop = float(ms["op_availability"].mean()) * 100.0
            slines.append(
                f"{albl if pi == 0 else ''} & {pt} & {msev:.3f} & {nex}/40 & {wsev:.3f} & {cat:.1f}\\% & {cr100:.2f} & {wst:.1f} & {aop:.2f}\\% \\\\"
            )
        if ai == 0:
            slines.append(r"\midrule")
    slines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_v18_continuous_crc.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(slines) + "\n")


def build_appendix_tables(df_2x2: pd.DataFrame, df_rshift: pd.DataFrame, df_mnar: pd.DataFrame, df_gcrc: pd.DataFrame, df_lm: pd.DataFrame):
    m2_order = [
        ("CC-Unweighted", "CC-Unweighted"),
        ("Weighted-CP (Good w)", "Weighted-CP (Good $w$)"),
        ("IPCW-Shift (Good w)", "IPCW-Shift (Good $w$)"),
        ("DR-Shift-1st (Bad w)", "DR-Shift-1st (Bad $w$)"),
        ("DR-Shift-1st (Good w)", "DR-Shift-1st (Good $w$)"),
        ("DR2 (Bad w, Bad m0)", "$\\mathrm{DR}^2$ (Bad $w$, Bad $m_0$)"),
        ("DR2 (Good w, Bad m0)", "$\\mathrm{DR}^2$ (Good $w$, Bad $m_0$)"),
        ("DR2 (Bad w, Good m0)", "$\\mathrm{DR}^2$ (Bad $w$, Good $m_0$)"),
        ("DR2 (Good w, Good m0)", "$\\mathrm{DR}^2$ (Good $w$, Good $m_0$)"),
    ]
    lines_b = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.94}",
        r"\caption{Verification of Theorem~\ref{thm:dr_shift} (\ref{app:shift}). Panel~A: $200$-trial exact discrete bounded $2\times 2$ oracle study ($Z \in \{-2,-1,0,1,2\}$, unclipped $w^*(z) \in [0.25, 3.0]$, exact finite-sum $m^*_0(q\mid z)$, $G^*(\tau\mid z) \ge 0.1623 > \eta=0.10$) reporting all four $\mathrm{DR}^2$ corners across $K \in \{80, 320, 640\}$ (in $K=640$, parenthetical \emph{Bias SE} is the Monte Carlo standard error of the mean CDF bias). Panel~B: Real-fleet operating-regime shift (MIT, TJU, FD002, FD004 $\times 5$ seeds) using disjoint $2$-fold cross-rotated adaptation vs.\ evaluation target pools on post-burn-in cycles $t \ge 10$.}",
        r"\label{tab:v19_appendix_shift}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: Exact Discrete Bounded Oracle Study ($200$ Trials; Fixed-$q^*$ CDF Bias, CDF RMSE, Mean Bias SE, and Coverage)}} \\",
        r"Estimator / Corner & \multicolumn{2}{c}{$K = 80$} & \multicolumn{2}{c}{$K = 320$} & \multicolumn{3}{c}{$K = 640$} \\",
        r" & CDF Bias & CDF RMSE & CDF Bias & CDF RMSE & CDF Bias (Bias SE) & CDF RMSE & Post-Inv.\ Cov. \\",
        r"\midrule",
    ]
    for mk, mtex in m2_order:
        vals = []
        for Kv in [80, 320, 640]:
            sk = df_2x2[(df_2x2["K"] == Kv) & (df_2x2["method"] == mk)]
            bias = float(sk["cdf_bias_qstar"].mean())
            rmse = float(np.sqrt(np.mean(sk["cdf_bias_qstar"] ** 2)))
            se = float(np.std(sk["cdf_bias_qstar"], ddof=1) / np.sqrt(len(sk)))
            cov = float(sk["coverage"].mean())
            if Kv < 640:
                vals.extend([f"${bias:+.4f}$", f"{rmse:.4f}"])
            else:
                vals.extend([f"${bias:+.4f}$ ({se:.4f})", f"{rmse:.4f}", f"{cov:.4f}"])
        lines_b.append(f"{mtex} & " + " & ".join(vals) + r" \\")
    lines_b += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel B: Disjoint Adaptation-Pool vs.\ Evaluation-Pool Real-Fleet Shift (Practical Mode, $G=3, t \ge 10$, $4$ Fleets $\times 5$ Seeds)}} \\",
        r"Method & \multicolumn{3}{c}{$40\%$ Strong Covariate Censoring ($\mathrm{Cov}_2 / \mathrm{NW} / \mathrm{Cov}_1$)} & \multicolumn{4}{c}{$60\%$ Strong Covariate Censoring ($\mathrm{Cov}_2 / q_{10} / \mathrm{NW} / \mathrm{Cov}_1$)} \\",
        r"\midrule",
    ]
    for mk, mtex in [
        ("Weighted-CP", "Weighted-CP"),
        ("IPCW-Shift", "IPCW-Shift"),
        ("DR-Unweighted (w=1)", "DR-Unweighted ($w=1$)"),
        ("DR-SurvUnit-Shift (1st)", "DR-SurvUnit-Shift (1st)"),
        ("DR2-Shift (Misspec w=1)", "$\\mathrm{DR}^2$-Shift (Misspec $w=1$)"),
        ("DR2-SurvUnit-Shift", "$\\mathrm{DR}^2$-SurvUnit-Shift"),
    ]:
        s40 = df_rshift[(np.isclose(df_rshift["censor_rate"], 0.40)) & (df_rshift["method"] == mk)]
        s60 = df_rshift[(np.isclose(df_rshift["censor_rate"], 0.60)) & (df_rshift["method"] == mk)]
        lines_b.append(
            f"{mtex} & {float(s40['cov2_unit'].mean()):.3f} & {float(s40['norm_winkler2'].mean()):.3f} & {float(s40['cov1_unit'].mean()):.3f} & "
            f"{float(s60['cov2_unit'].mean()):.3f} & {float(s60['cov2_q10'].mean()):.3f} & {float(s60['norm_winkler2'].mean()):.3f} & {float(s60['cov1_unit'].mean()):.3f} \\\\"
        )
    lines_b += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_v19_appendix_shift.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_b) + "\n")

    # Appendix C Table: Leak-free analytical-oracle MNAR bounds + Audit counts + 80 Split-by-Lead-Time + Integer Landmarks
    s16_aud = df_mnar[(np.isclose(df_mnar["gamma_true"], 1.6)) & (df_mnar["method"] == "Retrospective-Audit Sharp-LP")]
    s20_aud = df_mnar[(np.isclose(df_mnar["gamma_true"], 2.0)) & (df_mnar["method"] == "Retrospective-Audit Sharp-LP")]
    n16_p = int(s16_aud["underest_sqrt"].sum())
    n20_p = int(s20_aud["underest_sqrt"].sum())
    und16 = float(s16_aud["underest_sqrt"].mean()) * 100.0
    und20 = float(s20_aud["underest_sqrt"].mean()) * 100.0
    n16_e = int(s16_aud["underest_eff_sqrt"].sum())
    n20_e = int(s20_aud["underest_eff_sqrt"].sum())
    geff16 = float(s16_aud["gamma_eff_min"].iloc[0])
    geff20 = float(s20_aud["gamma_eff_min"].iloc[0])

    lines_c = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.92}",
        f"\\caption{{Verification of \\ref{{app:mnar}} extensions. Panel~A: $200$-trial leak-free analytical-oracle MNAR study ($G^{{\\mathrm{{obs}}}}_r(u) > 0.15 > \\eta=0.10$ across full support $E \\le 110$, exact tied-time risk set $\\{{E>u, C\\ge u\\}}$, independent post-calibration $K_{{\\mathrm{{eval}}}}=5{{,}}000$; generator pairwise $\\Gamma_{{\\mathrm{{pair}}}} \\in \\{{1.6, 2.0\\}}$ corresponds to minimal observational budget $\\Gamma^*_{{\\mathrm{{eff}}}} = {geff16:.3f}, {geff20:.3f}$; for AIPCW + Audit $\\hat{{\\Gamma}}$, $\\hat{{\\Gamma}}_{{\\mathrm{{audit}}}} < \\Gamma_{{\\mathrm{{pair}}}}$ occurs in ${n16_p}/200$ (${und16:.1f}\\%$) and ${n20_p}/200$ (${und20:.1f}\\%$), and $\\hat{{\\Gamma}}_{{\\mathrm{{audit}}}} < \\Gamma^*_{{\\mathrm{{eff}}}}$ in ${n16_e}/200$ and ${n20_e}/200$; Penalty $\\hat{{q}}_{{\\mathrm{{naive}}}}$ is evaluated at each trial's naive threshold $\\hat{{q}}_{{\\mathrm{{naive}}}}$). Panel~B: Real-fleet MNAR maintenance across $80$ split-by-lead-time evaluations ($20$ fleet splits $\\times 4$ lead times). Panel~C: Integer-milestone survival landmarks $t_0 = \\lfloor Q_p(E_{{\\mathrm{{train}}}}) \\rfloor$ (Theorem~\\ref{{thm:landmark}}).}}",
        r"\label{tab:v19_appendix_mnar}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{Panel A: Analytical-Oracle MNAR Sensitivity Envelopes at $\\Gamma_{{\\mathrm{{pair}}}} = 1.6$ ($\\Gamma^*_{{\\mathrm{{eff}}}}={geff16:.3f}$) and $\\Gamma_{{\\mathrm{{pair}}}} = 2.0$ ($\\Gamma^*_{{\\mathrm{{eff}}}}={geff20:.3f}$)}}}} \\\\",
        r" & \multicolumn{3}{c}{Generator Pairwise $\Gamma_{\mathrm{pair}} = 1.6$} & \multicolumn{3}{c}{Generator Pairwise $\Gamma_{\mathrm{pair}} = 2.0$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Point Estimator + Sensitivity Penalty & Cov. & $+\infty$ \% & Penalty $\hat{q}_{\mathrm{naive}}$ & Cov. & $+\infty$ \% & Penalty $\hat{q}_{\mathrm{naive}}$ \\",
        r"\midrule",
    ]
    for mk, mtex in [
        ("Naive CAR (Gamma=1)", "AIPCW + Naive CAR ($\\Gamma=1$)"),
        ("Sharp-LP Gamma-DR (Oracle m*)", "AIPCW + Relaxed-LP $b_{\\mathrm{LP}}$ ($\\Gamma_{\\mathrm{pair}}$, $m^*_{\\mathrm{obs}}$)"),
        ("Sharp-LP Gamma-DR (at Gamma*_eff)", "AIPCW + Relaxed-LP $b_{\\mathrm{LP}}$ ($\\Gamma^*_{\\mathrm{eff}}$, $m^*_{\\mathrm{obs}}$)"),
        ("HazardCap-LP Gamma-DR (Oracle m*)", "AIPCW + Hazard-Capped $b^*_{\\mathrm{disc}}$ ($\\Gamma_{\\mathrm{pair}}$, $m^*_{\\mathrm{obs}}$)"),
        ("Sharp-LP Gamma-DR (Plug-in m)", "AIPCW + Relaxed-LP $b_{\\mathrm{LP}}$ (Plug-in $\\hat{m}$)"),
        ("Centered-MAD Gamma-DR (Oracle m*)", "AIPCW + Centered-MAD (Analytical $m^*_{\\mathrm{obs}}$)"),
        ("DistFree v<=1/2 Gamma-DR", "AIPCW + Dist.-Free $v \\le 1/2$"),
        ("Uncentered-m Gamma-IPCW", "Pure IPCW ($\\hat{m}\\equiv 0$) + Uncentered-$m^*_{\\mathrm{obs}}$"),
        ("Relaxed-Opt (Gamma-1)/(Gamma+1) IPCW", "Pure IPCW ($\\hat{m}\\equiv 0$) + $m$-Free $(\\Gamma-1)/(\\Gamma+1)$"),
        ("Outcome-Free Gamma-IPCW", "Pure IPCW ($\\hat{m}\\equiv 0$) + One-Sided $(1-\\Gamma^{-1})$"),
        ("Retrospective-Audit Sharp-LP", f"AIPCW + Audit $\\hat{{\\Gamma}}$ (${n16_p}/200, {n20_p}/200 < \\Gamma_{{\\mathrm{{pair}}}}$)"),
    ]:
        s16 = df_mnar[(np.isclose(df_mnar["gamma_true"], 1.6)) & (df_mnar["method"] == mk)]
        s20 = df_mnar[(np.isclose(df_mnar["gamma_true"], 2.0)) & (df_mnar["method"] == mk)]
        lines_c.append(
            f"{mtex} & {float(s16['coverage'].mean()):.3f} & {float(s16['is_inf'].mean())*100.0:.1f}\\% & {float(s16['pen_at_q90'].mean()):.4f} & "
            f"{float(s20['coverage'].mean()):.3f} & {float(s20['is_inf'].mean())*100.0:.1f}\\% & {float(s20['pen_at_q90'].mean()):.4f} \\\\"
        )
    lines_c += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel B: Real-Fleet MNAR Maintenance ($20$ Fleet Splits $\times 4$ Lead Times $= 80$ Split-by-Lead-Time Evaluations, $\alpha_{\mathrm{risk}}=0.05$)}} \\",
        r"Policy & Mean Fail & Max Lead-Time Mean & Worst Split-Lead Cell & Cells $>5\%$ & $\mathrm{CR}_{100}$ & Physical Waste \\",
        r"\midrule",
    ]
    for pk, ptex in [
        ("WC-PO-CRC (Exchangeable)", "WC-PO-CRC (Exchangeable, No CAR)"),
        ("DR-CRC (Gamma=1.0 CAR)", "DR-SurvUnit-CRC ($\\Gamma=1.0$ CAR)"),
        ("Gamma-DR-CRC (Retrospective 20% Cal-RUL Proxy)", "$\\Gamma$-DR-CRC (Retrosp.\\ $20\\%$ Cal-RUL Proxy)"),
        ("Gamma-DR-CRC (Gamma=1.5)", "$\\Gamma$-DR-CRC ($\\Gamma=1.5$)"),
        ("Gamma-DR-CRC (Gamma=2.0)", "$\\Gamma$-DR-CRC ($\\Gamma=2.0$)"),
    ]:
        sp = df_gcrc[df_gcrc["policy"] == pk]
        mf = float(sp["failure_rate"].mean()) * 100.0
        mlm = float(sp.groupby("lead_time")["failure_rate"].mean().max()) * 100.0
        wss = float(sp["failure_rate"].max()) * 100.0
        nex = int(sp["exceeds_005"].sum())
        cr = float(sp["cost_rate_100"].mean())
        ws = float(sp["mean_wasted_rul"].mean())
        lines_c.append(f"{ptex} & {mf:.2f}\\% & {mlm:.2f}\\% & {wss:.1f}\\% & {nex}/80 & {cr:.2f} & {ws:.1f} \\\\")
    lines_c += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel C: Predetermined Integer-Milestone Survival Landmarks $t_0 = \lfloor Q_p(E_{\mathrm{train}}) \rfloor$ (Practical Mode, \texttt{Cov-60\%}, $20$ Splits)}} \\",
        r"Landmark Method & Q25 $\mathrm{Cov}_2$ & Q25 $\mathrm{NW}$ & Q50 $\mathrm{Cov}_2$ & Q50 $\mathrm{NW}$ & Q75 $\mathrm{Cov}_2$ (Fallback \%) & Q75 $\mathrm{NW}$ \\",
        r"\midrule",
    ]
    for mk in ["CC-Landmark", "IPCW-Landmark", "DR-SurvUnit-Landmark"]:
        q25 = df_lm[(df_lm["landmark"] == "Q25") & (df_lm["method"] == mk)]
        q50 = df_lm[(df_lm["landmark"] == "Q50") & (df_lm["method"] == mk)]
        q75 = df_lm[(df_lm["landmark"] == "Q75") & (df_lm["method"] == mk)]
        fb75 = f" ({float(q75['global_fallback_used'].mean())*100.0:.0f}\\%)" if mk == "DR-SurvUnit-Landmark" else ""
        lines_c.append(
            f"{mk} & {float(q25['cov2_unit'].mean()):.3f} & {float(q25['norm_winkler2'].mean()):.3f} & "
            f"{float(q50['cov2_unit'].mean()):.3f} & {float(q50['norm_winkler2'].mean()):.3f} & "
            f"{float(q75['cov2_unit'].mean()):.3f}{fb75} & {float(q75['norm_winkler2'].mean()):.3f} \\\\"
        )
    lines_c += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_v19_appendix_mnar.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_c) + "\n")


def build_figures(df_cal: pd.DataFrame, df_band: pd.DataFrame, df_sev: pd.DataFrame, df_2x2: pd.DataFrame, df_mnar: pd.DataFrame, df_lm: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)

    ax = axes[0]
    c60 = df_cal[np.isclose(df_cal["censor_rate"], 0.60)]
    piv = c60.groupby(["dataset", "method"])["norm_winkler2"].mean().unstack("method").loc[ALL_DS]
    y_pos = np.arange(len(ALL_DS))
    ax.scatter(piv["CC-Unit-CQR"], y_pos - 0.16, color="#D9822B", marker="s", s=34, label="CC-Unit-CQR")
    ax.scatter(piv["IPCW-SurvUnit"], y_pos, color="#2B4C7E", marker="^", s=36, label="IPCW-SurvUnit")
    ax.scatter(piv["DR-SurvUnit-CP"], y_pos + 0.16, color="#00A087", marker="o", s=40, label="DR-SurvUnit-CP")
    for idx_d, ds in enumerate(ALL_DS):
        ax.plot([piv.loc[ds, "DR-SurvUnit-CP"], piv.loc[ds, "IPCW-SurvUnit"]], [idx_d + 0.16, idx_d], color="#99A3B0", lw=0.8, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ALL_DS)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Winkler (NW, lower is better)")
    ax.set_title("a  Per-Benchmark NW at 60% Censoring", loc="left", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    pb = df_band.groupby(["dataset", "method"])["sim_cov2"].mean().unstack("method").loc[ALL_DS]
    x = np.arange(len(ALL_DS))
    w = 0.26
    ax.bar(x - w, pb["CC-Band"], width=w, color="#D9822B", alpha=0.85, label="CC-Band (Finite)")
    ax.bar(x, pb["DR-Band (Practical + Tail-PI)"], width=w, color="#2B4C7E", alpha=0.90, label="DR-Band (Finite)")
    ax.bar(x + w, pb["DR-Band (Strict Theory)"], width=w, color="#00A087", alpha=0.90, label=r"DR-Band (Strict $+\infty$)")
    ax.axhline(0.90, color="#D6453A", linestyle="--", lw=1.2, label="Nominal 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DS, rotation=32, ha="right")
    ax.set_ylim(0.24, 1.19)
    ax.set_ylabel(r"Simultaneous Coverage $\mathbb{P}(\forall t)$")
    ax.set_title("b  Trajectory Band Boundary (60% Cens.)", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)

    ax = axes[2]
    s05 = df_sev[np.isclose(df_sev["alpha_sev"], 0.05)]
    pols = [
        ("Point-Threshold", "Point\nThresh.", "#D6453A"),
        ("Pooled-CQR-Policy", "Pooled\nCQR", "#D9822B"),
        ("WC-PO-CRC-Sev", "WC-PO\nCRC (FS)", "#00A087"),
        ("DR-SurvUnit-CRC-Sev", "DR-CRC\nSev", "#2B4C7E"),
    ]
    rng_j = np.random.default_rng(42)
    for idx_p, (pk, plbl, col) in enumerate(pols):
        vals = s05[s05["policy"] == pk]["severity_loss"].to_numpy()
        jit = rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full_like(vals, idx_p) + jit, vals, color=col, alpha=0.55, s=18)
        ax.hlines(float(np.mean(vals)), idx_p - 0.24, idx_p + 0.24, color="black", lw=2.0)
    ax.axhline(0.05, color="#D6453A", linestyle="--", lw=1.2, label="Target 0.05")
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([p[1] for p in pols])
    ax.set_ylabel("Split Empirical Shortfall Severity")
    ax.set_title("c  Split-Level Risk Dispersion (40 Splits)", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper right")

    fig.savefig(os.path.join(FIG_DIR, "fig_v19_main_tradeoffs.pdf"), bbox_inches="tight")
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 3, figsize=(11.0, 3.30), constrained_layout=True)

    a = ax2[0]
    ks = [80, 160, 320, 640]
    for mk, lbl, col, ls, mk_s in [
        ("DR-Shift-1st (Bad w)", r"1st-Order DR (Bad $w$)", "#D6453A", "--", "x"),
        ("DR2 (Bad w, Bad m0)", r"$\mathrm{DR}^2$ (Bad $w$, Bad $m_0$)", "#D9822B", "--", "s"),
        ("DR2 (Good w, Bad m0)", r"$\mathrm{DR}^2$ (Good $w$, Bad $m_0$)", "#7B61FF", "-.", "^"),
        ("DR2 (Bad w, Good m0)", r"$\mathrm{DR}^2$ (Bad $w$, Good $m_0$)", "#00A087", "-", "d"),
        ("DR2 (Good w, Good m0)", r"$\mathrm{DR}^2$ (Both Good)", "#2B4C7E", "-", "o"),
    ]:
        rmses = [
            float(np.sqrt(np.mean(df_2x2[(df_2x2["K"] == kv) & (df_2x2["method"] == mk)]["cdf_bias_qstar"] ** 2)))
            for kv in ks
        ]
        a.plot(ks, rmses, label=lbl, color=col, linestyle=ls, marker=mk_s, lw=1.6, markersize=5)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks(ks)
    a.set_xticklabels([str(k) for k in ks])
    a.set_xlabel(r"Calibration Fleet Size $K$")
    a.set_ylabel(r"Fixed-$q^*$ CDF RMSE (log scale)")
    a.set_title("a  Exact 4-Corner Discrete Oracle", loc="left", fontweight="bold")
    a.grid(True, which="both", linestyle=":", alpha=0.5)
    a.legend(frameon=False, fontsize=7.1)

    b = ax2[1]
    gs = [1.3, 1.6, 2.0]
    for mk, lbl, col, mk_s in [
        ("Outcome-Free Gamma-IPCW", r"One-Sided $(1-\Gamma^{-1})$ IPCW", "#D6453A", "s"),
        ("Relaxed-Opt (Gamma-1)/(Gamma+1) IPCW", r"$m$-Free $(\Gamma-1)/(\Gamma+1)$ IPCW", "#E18727", "v"),
        ("Uncentered-m Gamma-IPCW", r"Uncentered-$m^*$ IPCW", "#7E6148", "^"),
        ("Centered-MAD Gamma-DR (Oracle m*)", "Centered-MAD DR", "#7B61FF", "d"),
        ("Sharp-LP Gamma-DR (Oracle m*)", "Relaxed-LP DR (Thm. 7)", "#00A087", "o"),
    ]:
        pens = [float(df_mnar[(np.isclose(df_mnar["gamma_true"], gv)) & (df_mnar["method"] == mk)]["pen_at_q90"].mean()) for gv in gs]
        b.plot(gs, pens, label=lbl, color=col, marker=mk_s, lw=1.6, markersize=5.0)
    b.set_xticks(gs)
    b.set_ylim(0.0, 0.52)
    b.set_xlabel(r"Generator Pairwise MNAR Budget $\Gamma_{\mathrm{pair}}$")
    b.set_ylabel(r"Penalty at Naive Threshold $\hat{q}_{\mathrm{naive}}$")
    b.set_title("b  MNAR Sensitivity Envelope Contraction", loc="left", fontweight="bold")
    b.grid(True, linestyle=":", alpha=0.5)
    b.legend(frameon=False, loc="upper left", fontsize=6.8)

    c = ax2[2]
    lms = ["Q25", "Q50", "Q75"]
    x_lm = np.arange(len(lms))
    for mk, lbl, col, off in [
        ("CC-Landmark", "CC-Landmark", "#D9822B", -0.22),
        ("IPCW-Landmark", "IPCW-Landmark", "#2B4C7E", 0.0),
        ("DR-SurvUnit-Landmark", "DR-Landmark", "#00A087", 0.22),
    ]:
        nws = [float(df_lm[(df_lm["landmark"] == lv) & (df_lm["method"] == mk)]["norm_winkler2"].mean()) for lv in lms]
        c.bar(x_lm + off, nws, width=0.22, color=col, alpha=0.90, label=lbl)
    c.set_xticks(x_lm)
    c.set_xticklabels(["Q25", "Q50", "Q75"])
    c.set_ylim(0.0, 1.15)
    c.set_xlabel(r"Predetermined Integer Milestone $t_0$")
    c.set_ylabel("Post-Landmark NW (lower is better)")
    c.set_title("c  Survival-Conditioned Landmarks", loc="left", fontweight="bold")
    c.grid(axis="y", linestyle=":", alpha=0.5)
    c.legend(frameon=False, loc="upper right", fontsize=7.2)

    fig2.savefig(os.path.join(FIG_DIR, "fig_v19_appendix_extensions.pdf"), bbox_inches="tight")
    plt.close(fig2)


def build_extra_main_figures(df_cal: pd.DataFrame, df_abl: pd.DataFrame, df_stress: pd.DataFrame, df_maint: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.30), constrained_layout=True)
    crates = [0.0, 0.20, 0.40, 0.60]
    c_pct = [0, 20, 40, 60]
    series = [
        ("Pooled-CQR", "Pooled-CQR", "#D6453A", ":", "x"),
        ("CC-Unit-CQR", "CC-Unit-CQR", "#D9822B", "--", "s"),
        ("KM-Prefix-Impute", "KM-Prefix-Imp.", "#E18727", ":", "v"),
        ("Adaptive-CSA", "Adaptive-CSA", "#7E6148", "-.", "d"),
        ("IPCW-SurvUnit", "IPCW-SurvUnit", "#3C5488", "--", "^"),
        ("Matched-PAV-IPCW", r"Matched-PAV ($\hat{m}\equiv 0$)", "#7B61FF", "-.", "D"),
        ("DR-SurvUnit-CP", "DR-SurvUnit (Pract.)", "#2B4C7E", "-", "o"),
        ("DR-Strict-Stage", "DR-SurvUnit (Strict)", "#00A087", "-", "P"),
    ]
    ax = axes[0]
    for mk, lbl, col, ls, ms in series:
        ys = [float(df_cal[(np.isclose(df_cal["censor_rate"], cr)) & (df_cal["method"] == mk)]["cov2_unit"].mean()) for cr in crates]
        ax.plot(c_pct, ys, label=lbl, color=col, linestyle=ls, marker=ms, lw=1.6, markersize=5)
    ax.axhline(0.90, color="#0F172A", linestyle="--", lw=1.0, alpha=0.75)
    ax.set_xticks(c_pct)
    ax.set_xlabel("Target Censoring Rate (%)")
    ax.set_ylabel("Two-Sided Unit Coverage")
    ax.set_title("a  Coverage vs. Pilot-Frozen Censoring", loc="left", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=6.7, loc="lower left")

    ax = axes[1]
    for mk, lbl, col, ls, ms in series[:-1]:
        ys = [float(df_cal[(np.isclose(df_cal["censor_rate"], cr)) & (df_cal["method"] == mk)]["finite_norm_winkler2"].mean()) for cr in crates]
        ax.plot(c_pct, ys, label=lbl, color=col, linestyle=ls, marker=ms, lw=1.6, markersize=5)
    ax.set_xticks(c_pct)
    ax.set_xlabel("Target Censoring Rate (%)")
    ax.set_ylabel("Normalized Winkler NW (lower is better)")
    ax.set_title("b  Interval Efficiency (100% Finite)", loc="left", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[2]
    abl_steps = [
        ("0_CC-Asym-Global", "0: CC\nAsym"),
        ("1b_IPCW-MatchedGridPAV-Global", "1b: IPCW\nMatched"),
        ("2_DR-Pure-AIPCW-Global", "2: +Pure\nAIPCW"),
        ("3_DR-Plus-PrefixClip-Global", "3: +Prefix\nClip"),
        ("4_DR-Plus-TailPI-Global", "4: +Tail\nPI"),
        ("5_DR-Full-StageG3", "5: +Stage\n" + r"$G=3$"),
    ]
    x_a = np.arange(len(abl_steps))
    nws_a = [float(df_abl[df_abl["variant"] == vk]["norm_winkler2"].mean()) for vk, _ in abl_steps]
    cols_a = ["#94A3B8", "#64748B", "#D9822B", "#00A087", "#2B4C7E", "#1E3A8A"]
    bars = ax.bar(x_a, nws_a, width=0.58, color=cols_a, alpha=0.90)
    for bi, v in zip(bars, nws_a):
        ax.text(bi.get_x() + bi.get_width() / 2.0, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x_a)
    ax.set_xticklabels([lbl for _, lbl in abl_steps], fontsize=7.2)
    ax.set_ylim(0.0, 1.72)
    ax.set_ylabel("NW at 60% Censoring")
    ax.set_title("c  Matched-Rule Ablation (60% Cens.)", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig_v19_censoring_and_ablation.pdf"), bbox_inches="tight")
    plt.close(fig)

    fig3, ax3 = plt.subplots(1, 3, figsize=(11.0, 3.30), constrained_layout=True)

    a = ax3[0]
    regs = ["Cov-60%", "Cov-70%", "CAR-60%", "CompRisk-60%", "Inf-40%"]
    xr = np.arange(len(regs))
    w = 0.20
    for off, mk, lbl, col in [
        (-1.5 * w, "CC-Unit-CQR", "CC-Unit-CQR", "#D9822B"),
        (-0.5 * w, "Adaptive-CSA", "Adaptive-CSA", "#7E6148"),
        (0.5 * w, "IPCW-Cox", "IPCW-Cox", "#3C5488"),
        (1.5 * w, "DR-SurvUnit-DynCox", "DR-DynCox", "#00A087"),
    ]:
        vals = [float(df_stress[(df_stress["regime"] == rg) & (df_stress["method"] == mk)]["norm_winkler2"].mean()) for rg in regs]
        a.bar(xr + off, vals, width=w, color=col, alpha=0.90, label=lbl)
    a.set_xticks(xr)
    a.set_xticklabels(regs, rotation=24, ha="right", fontsize=8.0)
    a.set_ylim(0.0, 1.65)
    a.set_ylabel("Normalized Winkler NW")
    a.set_title("a  Non-Independent Stress Regimes", loc="left", fontweight="bold")
    a.grid(axis="y", linestyle=":", alpha=0.5)
    a.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.8)

    b = ax3[1]
    m05 = df_maint[np.isclose(df_maint["alpha_risk"], 0.05)]
    mc_rates = [0.20, 0.40, 0.60]
    mc_pct = [20, 40, 60]
    for pk, lbl, col, ls, mk_s in [
        ("Pooled-CQR-Policy", "Pooled-CQR", "#D9822B", "--", "s"),
        ("CC-Unit-CRC", "CC-Unit-CRC", "#7E6148", ":", "^"),
        ("DR-SurvUnit-CRC", "DR-SurvUnit-CRC", "#2B4C7E", "-", "o"),
        ("WC-PO-CRC", "WC-PO-CRC (Trunc. FS)", "#00A087", "-", "P"),
    ]:
        f_means = [float(m05[(np.isclose(m05["censor_rate"], cr)) & (m05["policy"] == pk)]["failure_rate"].mean()) * 100.0 for cr in mc_rates]
        b.plot(mc_pct, f_means, label=lbl, color=col, linestyle=ls, marker=mk_s, lw=1.7, markersize=5.5)
    b.axhline(5.0, color="#D6453A", linestyle="--", lw=1.2, label="Target 5%")
    b.set_xticks(mc_pct)
    b.set_ylim(-0.4, 9.2)
    b.set_xlabel("Target Censoring Rate (%)")
    b.set_ylabel("Fleet Mean Failure Rate (%)")
    b.set_title(r"b  Lead-Time Failure Control ($\alpha_{\mathrm{risk}}=5\%$)", loc="left", fontweight="bold")
    b.grid(True, linestyle=":", alpha=0.5)
    b.legend(frameon=False, loc="upper right", fontsize=6.9)

    c = ax3[2]
    m60 = m05[np.isclose(m05["censor_rate"], 0.60)]
    cc_inf_pct = float(m60[m60["policy"] == "CC-Unit-CRC"]["is_cycle1_inf"].mean()) * 100.0
    wc_viol_60 = int(m60[m60["policy"] == "WC-PO-CRC"]["exceeds_target"].sum())
    wc_n_60 = int(len(m60[m60["policy"] == "WC-PO-CRC"]))
    pts = [
        ("Point-Threshold", "Point-Thresh.", "#D6453A", "X", (-6, 5), "right", 58, 4),
        ("Native-q10-Policy", r"Native-$q_{0.10}$", "#E18727", "d", (6, 3), "left", 58, 4),
        ("Pooled-CQR-Policy", "Pooled-CQR", "#7E6148", "s", (8, -11), "left", 72, 3),
        ("CC-Unit-CRC", f"CC-Unit-CRC\n({cc_inf_pct:.1f}% $+\\infty$)", "#64748B", "^", (7, -6), "left", 58, 4),
        ("WC-PO-CRC", f"WC-PO-CRC\n({wc_viol_60}/{wc_n_60} >5%)", "#00A087", "P", (7, 2), "left", 60, 4),
        ("DR-SurvUnit-CRC", "DR-SurvUnit-CRC", "#2B4C7E", "o", (8, 9), "left", 44, 5),
    ]
    for pk, lbl, col, mk_s, xy_off, ha_m, msz, zord in pts:
        subp = m60[m60["policy"] == pk]
        fx = float(subp["failure_rate"].mean()) * 100.0
        cy = float(subp["cost_rate_100"].mean())
        ec = "white" if pk == "DR-SurvUnit-CRC" else "none"
        c.scatter([fx], [cy], color=col, marker=mk_s, s=msz, edgecolors=ec, linewidths=0.8, zorder=zord)
        c.annotate(lbl, (fx, cy), xytext=xy_off, textcoords="offset points", ha=ha_m, fontsize=6.9, color="#0F172A")
    c.axvline(5.0, color="#D6453A", linestyle="--", lw=1.1)
    c.set_yscale("log")
    c.set_xlim(-2.5, 62.0)
    c.set_ylim(0.32, 16.0)
    c.set_xlabel("Mean In-Service Failure Rate (%)")
    c.set_ylabel(r"Renewal-Reward Cost $\mathrm{CR}_{100}$ (log)")
    c.set_title("c  Uncapped Physical RUL Trade-Off (60%)", loc="left", fontweight="bold")
    c.grid(True, which="both", linestyle=":", alpha=0.5)

    fig3.savefig(os.path.join(FIG_DIR, "fig_v19_stress_and_maintenance.pdf"), bbox_inches="tight")
    plt.close(fig3)


def build_tab_backbones_and_runtime(df_bb: pd.DataFrame, df_rt: pd.DataFrame):
    bbs = ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]
    methods = ["Native Quantile", "Pooled-CQR", "CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.94}",
        r"\caption{Model-agnostic validation across four PHM backbones under $40\%$ pilot-frozen censoring ($3$ seeds, $1-\alpha=0.90$): final-cycle evaluation across all $707$ official right-censored NASA C-MAPSS test engines (Stage~1 calibrates without opening \texttt{RUL\_FD*.txt}; engine-count-weighted across FD001--FD004) and trajectory evaluation across four battery fleets ($383$ cells). Lowest two-sided Winkler score per backbone and domain is bolded.}",
        r"\label{tab:backbones_official}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6.2pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Official C-MAPSS ($707$ Engines)} & \multicolumn{3}{c}{Four Battery Fleets ($383$ Cells)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Backbone & Method & $\mathrm{Cov}_2$ & Winkler ($\downarrow$) & Pinball ($\downarrow$) & $\mathrm{Cov}_2$ & Winkler ($\downarrow$) & Pinball ($\downarrow$) \\",
        r"\midrule",
    ]
    for bi, bb in enumerate(bbs):
        sc = df_bb[(df_bb["backbone"] == bb) & (df_bb["domain"] == "cmapss")]
        sb = df_bb[(df_bb["backbone"] == bb) & (df_bb["domain"] == "battery")]
        c_rows, b_rows = {}, {}
        for m in methods:
            scm = sc[sc["method"] == m]
            w_eng = scm["n_eval_units"].to_numpy(dtype=np.float64)
            c_rows[m] = (
                float(np.average(scm["cov2"], weights=w_eng)),
                float(np.average(scm["winkler2"], weights=w_eng)),
                float(np.average(scm["pinball1"], weights=w_eng)),
            )
            sbm = sb[sb["method"] == m]
            b_rows[m] = (
                float(sbm["cov2"].mean()),
                float(sbm["winkler2"].mean()),
                float(sbm["pinball1"], ) if isinstance(sbm["pinball1"], float) else float(sbm["pinball1"].mean()),
            )
        best_cw = min(round(c_rows[m][1], 1) for m in methods)
        best_bw = min(round(b_rows[m][1], 1) for m in methods)
        for mi, m in enumerate(methods):
            cc, cw, cp = c_rows[m]
            bc, bw, bp = b_rows[m]
            cws = f"\\textbf{{{cw:.1f}}}" if abs(round(cw, 1) - best_cw) < 1e-9 else f"{cw:.1f}"
            bws = f"\\textbf{{{bw:.1f}}}" if abs(round(bw, 1) - best_bw) < 1e-9 else f"{bw:.1f}"
            m_disp = "Native-Quantile" if m == "Native Quantile" else m
            mlbl = f"\\textbf{{{m_disp}}}" if m == "DR-SurvUnit-CP" else m_disp
            lines.append(
                f"{bb if mi == 0 else ''} & {mlbl} & {cc:.3f} & {cws} & {cp:.2f} & {bc:.3f} & {bws} & {bp:.2f} \\\\"
            )
        if bi < len(bbs) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_backbones_official.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    rt_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\linespread{1.0}\selectfont\renewcommand{\arraystretch}{0.95}",
        r"\caption{Single-thread CPU runtime breakdown ($40\%$ pilot-frozen censoring, verified $G=3$ non-empty stages, seed~$42$): offline calibration time (ms) and online latency ($\mu$s) separated into single-unit single-step raw-sensor-to-interval P50/P95 latency (\emph{Raw$\to$Out P50/P95}), batch-amortized pre-featurized throughput (\emph{Batch BB}), and post-backbone $3$-stage lookup (\emph{Stage Lookup}, single-step P50 / batch).}",
        r"\label{tab:runtime}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\setbox0=\hbox{%",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Data & $K$ ($K_u$) & Cox (ms) & DynCox (ms) & DR-RF (ms) & DR-RBF (ms) & WC-CRC (ms) & DR-CRC (ms) & Raw$\to$Out P50/P95 ($\mu$s) & Batch BB ($\mu$s) & Stage Lookup ($\mu$s) \\",
        r"\midrule",
    ]
    for _, r in df_rt.iterrows():
        rt_lines.append(
            f"{r['dataset']} & {int(r['K_total'])} ({int(r['K_unc'])}) & "
            f"{float(r['ms_cox']):.1f} & {float(r['ms_dyncox']):.1f} & "
            f"{float(r['ms_dr_rf']):.0f} & {float(r['ms_dr_rbf']):.0f} & "
            f"{float(r['ms_wc_crc']):.1f} & {float(r['ms_dr_crc']):.0f} & "
            f"{float(r['us_single_step_p50']):.0f} / {float(r['us_single_step_p95']):.0f} & "
            f"{float(r['us_backbone_e2e']):.2f} & "
            f"{float(r['us_cp_lookup_single_p50']):.2f} ({float(r['us_cp_lookup']):.3f}) \\\\"
        )
    rt_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\resizebox{\textwidth}{!}{\box0}\else\box0\fi",
        r"\end{table*}",
    ]
    with open(os.path.join(TAB_DIR, "tab_runtime.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rt_lines) + "\n")


def main():
    df_cal = pd.read_csv(os.path.join(CSV_DIR, "v19_main_calibration.csv"))
    df_maint = pd.read_csv(os.path.join(CSV_DIR, "v19_main_maintenance.csv"))
    df_sev = pd.read_csv(os.path.join(CSV_DIR, "v19_continuous_crc.csv"))
    df_abl = pd.read_csv(os.path.join(CSV_DIR, "v19_ablation_60.csv"))
    df_band = pd.read_csv(os.path.join(CSV_DIR, "v19_simultaneous_bands.csv"))
    df_inf = pd.read_csv(os.path.join(CSV_DIR, "v19_dataset_inference.csv"))
    df_nat = pd.read_csv(os.path.join(CSV_DIR, "v19_native_cmapss.csv"))
    df_2x2 = pd.read_csv(os.path.join(CSV_DIR, "v19_dr2_shift_2x2_exact.csv"))
    df_rshift = pd.read_csv(os.path.join(CSV_DIR, "v19_dr2_shift_real_indep.csv"))
    df_mnar = pd.read_csv(os.path.join(CSV_DIR, "v19_mnar_comparators.csv"))
    df_gcrc = pd.read_csv(os.path.join(CSV_DIR, "v19_gamma_crc.csv"))
    df_stress = pd.read_csv(os.path.join(CSV_DIR, "v19_stress_censoring.csv"))
    df_lm = pd.read_csv(os.path.join(CSV_DIR, "v19_dynamic_landmark.csv"))
    df_bb = pd.read_csv(os.path.join(CSV_DIR, "v19_backbones_official.csv"))
    df_rt = pd.read_csv(os.path.join(CSV_DIR, "v19_runtime.csv"))

    build_tab_main_censoring(df_cal)
    build_tab_per_dataset_60(df_cal, df_inf)
    build_tab_strict_and_bands(df_band)
    build_tab_native_cmapss(df_nat)
    build_tab_cov_extreme(df_stress)
    build_tab_ablation_60(df_abl)
    build_tab_maintenance(df_maint, df_sev)
    build_tab_backbones_and_runtime(df_bb, df_rt)
    build_appendix_tables(df_2x2, df_rshift, df_mnar, df_gcrc, df_lm)
    build_figures(df_cal, df_band, df_sev, df_2x2, df_mnar, df_lm)
    build_extra_main_figures(df_cal, df_abl, df_stress, df_maint)
    print(f"All tables -> {TAB_DIR} and vector figures -> {FIG_DIR} generated successfully!", flush=True)


if __name__ == "__main__":
    main()
