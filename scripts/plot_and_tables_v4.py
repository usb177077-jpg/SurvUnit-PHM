"""Generate publication-grade v4 RESS vector PDF figures (figures_v4/) and booktabs tables (tables_v4/)
for DR-SurvUnit-CP & DR-SurvUnit-CRC.
"""
from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
TAB_DIR = os.path.join(ROOT, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

PAL = {
    "DR-SurvUnit-CP": "#0072B2",      # Primary deep blue (v4 flagship!)
    "DR-SurvUnit-CRC": "#0072B2",
    "DR-SurvUnit-Cox": "#0072B2",
    "DR-SurvUnit-Global": "#56B4E9",  # Sky blue
    "IPCW-SurvUnit": "#009E73",       # Teal (pure IPCW ablation)
    "IPCW-SurvUnit-CRC": "#009E73",
    "IPCW-KM": "#009E73",
    "IPCW-Cox": "#56B4E9",
    "CC-Unit-CQR": "#E69F00",         # Amber orange
    "CC-Unit-CRC": "#E69F00",
    "Pooled-CQR": "#D55E00",          # Vermilion
    "Pooled-CQR-Policy": "#D55E00",
    "Native-Quantile": "#7F7F7F",     # Slate gray
    "Native-q10-Policy": "#7F7F7F",
    "Point-Threshold": "#444444",     # Charcoal
}

MARK = {
    "DR-SurvUnit-CP": "o",
    "DR-SurvUnit-CRC": "o",
    "IPCW-SurvUnit": "D",
    "IPCW-SurvUnit-CRC": "D",
    "CC-Unit-CQR": "s",
    "CC-Unit-CRC": "s",
    "Pooled-CQR": "v",
    "Pooled-CQR-Policy": "v",
    "Native-Quantile": "x",
    "Native-q10-Policy": "x",
    "Point-Threshold": "P",
}


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35, color="#999999")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_fig2_censoring_curves(df_cal: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05))
    methods = ["Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]
    labels = {
        "Native-Quantile": "Native Quantile",
        "Pooled-CQR": "Pooled-CQR",
        "CC-Unit-CQR": "CC-Unit-CQR",
        "IPCW-SurvUnit": "IPCW-SurvUnit (Abl.)",
        "DR-SurvUnit-CP": "DR-SurvUnit-CP (Ours)",
    }
    xs = sorted(df_cal["censor_rate"].unique())
    x_pct = [int(round(100 * c)) for c in xs]
    panels = [
        ("cov2_unit", "(a) Two-Sided Unit Coverage", "Mean Unit Coverage", 0.90),
        ("winkler2", "(b) Strictly Proper Winkler Score", "Mean Winkler Score (cycles, $\\downarrow$)", None),
        ("cov2_q10", "(c) Worst-Decile ($q_{10}$) Unit Coverage", "10th-Percentile Unit Coverage", 0.90),
    ]
    for ax, (col, title, ylabel, ref_y) in zip(axes, panels):
        _clean_ax(ax)
        for m in methods:
            sub = df_cal[df_cal["method"] == m]
            ds_means = sub.groupby(["censor_rate", "dataset"])[col].mean().reset_index()
            g = ds_means.groupby("censor_rate")[col].agg(["mean", "sem"]).reindex(xs)
            lw = 2.25 if m == "DR-SurvUnit-CP" else 1.35
            ls = "-" if m in ("DR-SurvUnit-CP", "Pooled-CQR", "CC-Unit-CQR") else "--"
            z = 6 if m == "DR-SurvUnit-CP" else 3
            ax.plot(x_pct, g["mean"], marker=MARK[m], color=PAL[m], lw=lw, ls=ls, label=labels[m], zorder=z)
            ax.fill_between(x_pct, g["mean"] - g["sem"], g["mean"] + g["sem"], color=PAL[m], alpha=0.13 if m == "DR-SurvUnit-CP" else 0.06)
        if ref_y is not None:
            ax.axhline(ref_y, color="#222222", ls=":", lw=1.0, label="Nominal $1-\\alpha=0.90$" if col == "cov2_unit" else None)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Fleet Right-Censoring Rate (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_pct)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=True, columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "fig2_censoring_curves.pdf"))
    plt.close(fig)


def plot_fig3_double_robustness_and_convergence(df_dr: pd.DataFrame, df_conv: pd.DataFrame):
    """Flagship statistical innovation figure: 2x2 Double Robustness + Variance Reduction + Convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # (a) 2x2 Double Robustness coverage box/bar with +/- 1 SD (100 trials, 55% cov-dep censoring)
    ax = axes[0]
    _clean_ax(ax)
    order = [
        "Complete-Case",
        "Imputation (Bad m)",
        "IPCW (Bad G)",
        "IPCW (Good G)",
        "DR (Good G, Bad m)",
        "DR (Bad G, Good m)",
        "DR (Both Good)",
    ]
    short_lbl = ["CC", "Imp.\n(Bad $m$)", "IPCW\n(Bad $G$)", "IPCW\n(Good $G$)", "DR\n(Good $G$)", "DR\n(Good $m$)", "DR\n(Both)"]
    colors = ["#7F7F7F", "#B2182B", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#0072B2"]
    stats = df_dr.groupby("method")["cov"].agg(["mean", "std"]).reindex(order)
    x = np.arange(len(order))
    ax.bar(x, stats["mean"], yerr=stats["std"], capsize=3, color=colors, alpha=0.88, edgecolor="#333333", linewidth=0.5, error_kw={"lw": 1.0})
    ax.axhline(0.90, color="#111111", ls=":", lw=1.1, label="Nominal $0.90$")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=6.9)
    ax.set_ylabel("Empirical Coverage (Mean $\\pm$ SD)")
    ax.set_ylim(0.55, 0.98)
    ax.set_title("(a) 2$\\times$2 Double Robustness (55% Cens.)", pad=6)

    # (b) Convergence vs Fleet Size K (Mean Coverage)
    ax = axes[1]
    _clean_ax(ax)
    g_m = df_conv.groupby("K")[["cov_cc", "cov_ipcw", "cov_dr", "cov_exact"]].mean().reset_index()
    Ks = g_m["K"].to_numpy()
    ax.plot(Ks, g_m["cov_exact"], marker="s", color="#56B4E9", lw=1.4, ls="--", label="IPCW (Exact $w_{\\max}$)")
    ax.plot(Ks, g_m["cov_dr"], marker="o", color=PAL["DR-SurvUnit-CP"], lw=2.2, label="DR-SurvUnit (Ours)")
    ax.plot(Ks, g_m["cov_ipcw"], marker="D", color=PAL["IPCW-SurvUnit"], lw=1.5, ls="-.", label="IPCW (KM Stab.)")
    ax.plot(Ks, g_m["cov_cc"], marker="v", color=PAL["Pooled-CQR"], lw=1.5, ls=":", label="Complete-Case (Biased)")
    ax.axhline(0.90, color="#222222", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("Historical Fleet Size $K$ (log)")
    ax.set_ylabel("Mean Empirical Coverage")
    ax.set_ylim(0.83, 1.01)
    ax.set_title("(b) Coverage Convergence vs. $K$", pad=6)
    ax.legend(loc="upper right", fontsize=6.2)

    # (c) Semiparametric Efficiency: Coverage Standard Deviation vs K (DR strictly lower variance than IPCW!)
    ax = axes[2]
    _clean_ax(ax)
    g_s = df_conv.groupby("K")[["cov_ipcw", "cov_dr"]].std().reset_index()
    ax.plot(Ks, g_s["cov_ipcw"], marker="D", color=PAL["IPCW-SurvUnit"], lw=1.8, ls="--", label="Pure IPCW (Thm. 2)")
    ax.plot(Ks, g_s["cov_dr"], marker="o", color=PAL["DR-SurvUnit-CP"], lw=2.2, label="DR-SurvUnit (Thm. 3)")
    ax.fill_between(Ks, g_s["cov_dr"], g_s["cov_ipcw"], color=PAL["DR-SurvUnit-CP"], alpha=0.14, label="Efficiency Gain")
    ax.set_xscale("log")
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("Historical Fleet Size $K$ (log)")
    ax.set_ylabel("Coverage Std. Dev. ($\\downarrow$)")
    ax.set_title("(c) Semiparametric Variance Reduction", pad=6)
    ax.legend(loc="upper right", fontsize=6.6)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_double_robustness_and_convergence.pdf"))
    plt.close(fig)


def plot_fig4_per_dataset_and_stage(df_cal: pd.DataFrame):
    sub60 = df_cal[df_cal["censor_rate"] == 0.60]
    ds_order = ["MIT", "HUST", "TJU", "XJTU", "FD001", "FD002", "FD003", "FD004"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.15), gridspec_kw={"width_ratios": [1.35, 1.0]})
    _clean_ax(ax1)
    piv = sub60.groupby(["dataset", "method"])["winkler2"].mean().unstack()
    red_cc = [100.0 * (piv.loc[d, "CC-Unit-CQR"] - piv.loc[d, "DR-SurvUnit-CP"]) / piv.loc[d, "CC-Unit-CQR"] for d in ds_order]
    red_ip = [100.0 * (piv.loc[d, "IPCW-SurvUnit"] - piv.loc[d, "DR-SurvUnit-CP"]) / piv.loc[d, "IPCW-SurvUnit"] for d in ds_order]

    x = np.arange(len(ds_order))
    w = 0.36
    ax1.bar(x - w / 2, red_cc, width=w, color=PAL["CC-Unit-CQR"], alpha=0.90, label="vs. CC-Unit-CQR")
    ax1.bar(x + w / 2, red_ip, width=w, color=PAL["IPCW-SurvUnit"], alpha=0.90, label="vs. Pure IPCW-SurvUnit")
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.axvline(3.5, color="#888888", ls=":", lw=0.9)
    ylim_hi = max(max(red_cc + red_ip) * 1.24, 15.0)
    ax1.set_ylim(min(min(red_cc + red_ip) * 1.25, -4.5), ylim_hi)
    ax1.text(1.5, ylim_hi * 0.91, "Li-ion Batteries", ha="center", fontsize=7.5, color="#555555", style="italic")
    ax1.text(5.5, ylim_hi * 0.91, "NASA C-MAPSS Engines", ha="center", fontsize=7.5, color="#555555", style="italic")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_order)
    ax1.set_ylabel("Winkler Score Reduction by DR-SurvUnit-CP (%)")
    ax1.set_title("(a) Per-Benchmark Winkler Gain at 60% Censoring", pad=6)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=7.0)

    _clean_ax(ax2)
    sub40 = df_cal[df_cal["censor_rate"] == 0.40]
    stages = ["stage0_cov2", "stage1_cov2", "stage2_cov2"]
    st_labels = ["Early Life\n(Stage 0)", "Mid Life\n(Stage 1)", "Late / Near-EOL\n(Stage 2)"]
    st_methods = ["Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]
    sx = np.arange(3)
    for m in st_methods:
        vals = [sub40[sub40["method"] == m][c].mean() for c in stages]
        lw = 2.25 if m == "DR-SurvUnit-CP" else 1.35
        ls = "-" if m in ("DR-SurvUnit-CP", "Pooled-CQR", "CC-Unit-CQR") else "--"
        ax2.plot(sx, vals, marker=MARK[m], color=PAL[m], lw=lw, ls=ls, label=m if m != "DR-SurvUnit-CP" else "DR-SurvUnit-CP (Ours)")
    ax2.axhline(0.90, color="#222222", ls=":", lw=1.0, label="Nominal 0.90")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(st_labels)
    ax2.set_ylabel("Stage-Conditional Unit Coverage")
    ax2.set_title("(b) Causal Life-Stage Balance (40% Cens.)", pad=6)
    ax2.set_ylim(0.50, 0.99)
    ax2.legend(loc="lower center", ncol=2, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_per_dataset_and_stage.pdf"))
    plt.close(fig)


def plot_fig5_backbones_and_extreme(df_off: pd.DataFrame, df_bat: pd.DataFrame, df_cov: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1))
    b_order = ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]
    b_short = ["Q-HGB", "DeepEns", "CNN-GRU", "BiLSTM"]
    m_show = ["Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]
    x = np.arange(len(b_order))
    w = 0.16

    ax = axes[0]
    _clean_ax(ax)
    piv_off = df_off.groupby(["backbone", "method"])["final_winkler2"].mean().unstack()
    for i, m in enumerate(m_show):
        ax.bar(x + (i - 2) * w, [piv_off.loc[b, m] for b in b_order], width=w, color=PAL[m], label=m if m != "DR-SurvUnit-CP" else "DR-SurvUnit-CP (Ours)")
    ax.set_xticks(x)
    ax.set_xticklabels(b_short)
    ax.set_ylabel("Final-Cycle Winkler Score ($\\downarrow$)")
    ax.set_title("(a) Official C-MAPSS (707 Engines)", pad=6)

    ax = axes[1]
    _clean_ax(ax)
    piv_bat = df_bat.groupby(["backbone", "method"])["winkler2"].mean().unstack()
    for i, m in enumerate(m_show):
        ax.bar(x + (i - 2) * w, [piv_bat.loc[b, m] for b in b_order], width=w, color=PAL[m])
    ax.set_xticks(x)
    ax.set_xticklabels(b_short)
    ax.set_ylabel("Unit Mean Winkler Score ($\\downarrow$)")
    ax.set_title("(b) 4 Battery Fleets (40% Cens.)", pad=6)

    # (c) Strong Covariate-Dependent & 70% Extreme Censoring Winkler Score (consistent across all 3 panels!)
    ax = axes[2]
    _clean_ax(ax)
    df_sc = df_cov[df_cov["mechanism"] == "strong_covariate"] if "mechanism" in df_cov.columns else df_cov
    xs = sorted(df_sc["censor_rate"].unique())
    x_pct = [int(round(100 * c)) for c in xs]
    for m, lbl, mk, col, ls in [
        ("Pooled-CQR", "Pooled-CQR", "v", PAL["Pooled-CQR"], "--"),
        ("CC-Unit-CQR", "CC-Unit-CQR", "s", PAL["CC-Unit-CQR"], "-."),
        ("IPCW-KM", "IPCW-KM", "^", "#999999", ":"),
        ("IPCW-Cox", "IPCW-Cox", "D", PAL["IPCW-SurvUnit"], "--"),
        ("DR-SurvUnit-Cox", "DR-SurvUnit-Cox (Ours)", "o", PAL["DR-SurvUnit-CP"], "-"),
    ]:
        g = df_sc[df_sc["method"] == m].groupby("censor_rate")["winkler2"].mean().reindex(xs)
        ax.plot(x_pct, g, marker=mk, color=col, lw=2.2 if "DR" in m else 1.4, ls=ls, label=lbl)
    ax.set_xticks(x_pct)
    ax.set_xlabel("Strong Covariate Censoring (%)")
    ax.set_ylabel("Unit Mean Winkler Score ($\\downarrow$)")
    ax.set_title("(c) Strong Covariate Censoring (to 70%)", pad=6)
    ax.legend(loc="upper left", fontsize=6.4)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.35, 1.07), ncol=5, frameon=True, columnspacing=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "fig5_backbones_and_extreme.pdf"))
    plt.close(fig)


def plot_fig6_maintenance(df_maint: pd.DataFrame, df_ab: pd.DataFrame):
    m05 = df_maint[df_maint["alpha_risk"] == 0.05]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05))
    pols = ["Point-Threshold", "Native-q10-Policy", "Pooled-CQR-Policy", "CC-Unit-CRC", "IPCW-SurvUnit-CRC", "DR-SurvUnit-CRC"]
    plabels = {
        "Point-Threshold": "Point Threshold",
        "Native-q10-Policy": "Native $q_{0.10}$",
        "Pooled-CQR-Policy": "Pooled-CQR",
        "CC-Unit-CRC": "CC-Unit-CRC",
        "IPCW-SurvUnit-CRC": "IPCW-CRC",
        "DR-SurvUnit-CRC": "DR-SurvUnit-CRC (Ours)",
    }
    xs = sorted(m05["censor_rate"].unique())
    x_pct = [int(round(100 * c)) for c in xs]

    ax = axes[0]
    _clean_ax(ax)
    for p in pols:
        g = m05[m05["policy"] == p].groupby("censor_rate")["failure_rate"].mean().reindex(xs)
        ax.plot(x_pct, g, marker=MARK[p], color=PAL[p], lw=2.2 if p == "DR-SurvUnit-CRC" else 1.35, label=plabels[p])
    ax.axhline(0.05, color="#B2182B", ls="--", lw=1.1, label="Risk Limit $\\alpha_{\\mathrm{risk}}=0.05$")
    ax.set_xticks(x_pct)
    ax.set_xlabel("Fleet Right-Censoring Rate (%)")
    ax.set_ylabel("In-Service Failure Rate")
    ax.set_title("(a) Failure Risk Control ($\\alpha_{\\mathrm{risk}}=0.05$)", pad=6)

    ax = axes[1]
    _clean_ax(ax)
    m10 = df_maint[df_maint["alpha_risk"] == 0.10]
    for p in ["Pooled-CQR-Policy", "CC-Unit-CRC", "IPCW-SurvUnit-CRC", "DR-SurvUnit-CRC"]:
        g = m10[m10["policy"] == p].groupby("censor_rate")["mean_wasted_rul"].mean().reindex(xs)
        ax.plot(x_pct, g, marker=MARK[p], color=PAL[p], lw=2.2 if p == "DR-SurvUnit-CRC" else 1.4, label=plabels[p])
    ax.set_xticks(x_pct)
    ax.set_xlabel("Fleet Right-Censoring Rate (%)")
    ax.set_ylabel("Mean Wasted RUL (cycles, $\\downarrow$)")
    ax.set_title("(b) Wasted Asset Life ($\\alpha_{\\mathrm{risk}}=0.10$)", pad=6)
    ax.legend(loc="upper left", fontsize=6.6)

    ax = axes[2]
    _clean_ax(ax)
    cr = df_ab[df_ab["ablation"] == "cost_ratio"].groupby("param")[["cov2", "winkler2", "cov1"]].mean().reset_index()
    ax.plot(cr["param"], cr["cov1"], marker="P", color=PAL["Point-Threshold"], lw=1.4, ls="--", label="Point Threshold")
    ax.plot(cr["param"], cr["winkler2"], marker="v", color=PAL["Pooled-CQR"], lw=1.5, label="Pooled-CQR")
    ax.plot(cr["param"], cr["cov2"], marker="o", color=PAL["DR-SurvUnit-CRC"], lw=2.2, label="DR-SurvUnit-CRC (Ours)")
    ax.set_xlabel("Failure-to-Preventive Cost Ratio $C_f / C_p$")
    ax.set_ylabel("Renewal Cost Rate $\\mathrm{CR}_{100}$ ($\\downarrow$)")
    ax.set_title("(c) Renewal Cost Rate vs. $C_f / C_p$", pad=6)
    ax.legend(loc="upper left", fontsize=6.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=7, frameon=True, columnspacing=0.75, fontsize=6.7)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "fig6_maintenance_risk_cost.pdf"))
    plt.close(fig)


def plot_fig7_cases_and_ablations(cases: dict, df_ab: pd.DataFrame):
    # Separate crisp 2x2 Physical Case Studies (fig7) and 1x3 Ablations (fig8)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.5))
    panels = [
        ("MIT", "(a) MIT Fast-Charging LFP Cell"),
        ("TJU", "(b) TJU NCM Battery Cell"),
        ("FD001", "(c) NASA C-MAPSS FD001 Turbofan"),
        ("FD004", "(d) NASA C-MAPSS FD004 Multi-Regime Turbofan"),
    ]
    for ax, (key, title_prefix) in zip(axes.flat, panels):
        _clean_ax(ax)
        c = cases[key]
        cyc = np.asarray(c["cycles"])
        y = np.asarray(c["y_true"])
        pt = np.asarray(c["y_point"])
        p_lo, p_hi = np.asarray(c["pooled_lo2"]), np.asarray(c["pooled_hi2"])
        d_lo, d_hi = np.asarray(c["dr_lo2"]), np.asarray(c["dr_hi2"])

        ax.fill_between(cyc, d_lo, d_hi, color=PAL["DR-SurvUnit-CP"], alpha=0.22, label="DR-SurvUnit-CP 90% Band")
        ax.plot(cyc, p_lo, color=PAL["Pooled-CQR"], ls="--", lw=1.05, alpha=0.85, label="Pooled-CQR 90% Band")
        ax.plot(cyc, p_hi, color=PAL["Pooled-CQR"], ls="--", lw=1.05, alpha=0.85)
        ax.plot(cyc, y, color="#111111", lw=1.6, label="True RUL")
        ax.plot(cyc, pt, color="#555555", lw=1.0, ls=":", label="Point Forecast")
        ax.axhspan(0, 10.0, color="#D55E00", alpha=0.09, label="Lead-Time Zone ($\\mathrm{RUL}<L_{\\mathrm{lead}}$)")

        if c["trig_dr_crc"] is not None:
            ax.axvline(c["trig_dr_crc"], color=PAL["DR-SurvUnit-CRC"], ls="-.", lw=1.5, label="DR-SurvUnit-CRC Trigger")
        if c["trig_point"] is not None:
            ax.axvline(c["trig_point"], color="#B2182B", ls=":", lw=1.4, label="Point Policy Trigger")
        else:
            ax.text(0.97, 0.88, "Point Policy: Missed EOL (Fail)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.2, color="#B2182B", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#B2182B", lw=0.6))

        ax.set_title(f"{title_prefix} (Winkler: {c['winkler_pooled']:.0f} $\\rightarrow$ {c['winkler_dr']:.0f})", pad=5)
        ax.set_xlabel("Operating Cycle $t$")
        ax.set_ylabel("Remaining Useful Life (cycles)")
        ax.set_ylim(bottom=-2)

    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=True, columnspacing=1.1)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fig7_physical_case_studies.pdf"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.85))
    ax = axes[0]
    _clean_ax(ax)
    g = df_ab[df_ab["ablation"] == "n_stages"].groupby("param")[["winkler2", "pinball1"]].mean().reset_index()
    ax2 = ax.twinx()
    l1 = ax.plot(g["param"], g["winkler2"], marker="o", color=PAL["DR-SurvUnit-CP"], lw=1.8, label="Winkler Score ($\\downarrow$)")
    l2 = ax2.plot(g["param"], g["pinball1"], marker="s", color=PAL["IPCW-SurvUnit"], lw=1.6, ls="--", label="Pinball Loss ($\\downarrow$)")
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Number of Causal Life Stages $G$")
    ax.set_ylabel("Two-Sided Winkler Score", color=PAL["DR-SurvUnit-CP"])
    ax2.set_ylabel("One-Sided Pinball Loss", color=PAL["IPCW-SurvUnit"])
    ax.set_xticks(g["param"])
    ax.set_title("(a) Stage Granularity $G$", pad=6)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=6.9)

    ax = axes[1]
    _clean_ax(ax)
    g = df_ab[df_ab["ablation"] == "eta_floor"].groupby("param")[["cov2", "winkler2"]].mean().reset_index()
    ax2 = ax.twinx()
    l1 = ax.plot(g["param"], g["cov2"], marker="o", color=PAL["DR-SurvUnit-CP"], lw=1.8, label="Unit Coverage")
    l2 = ax2.plot(g["param"], g["winkler2"], marker="^", color=PAL["Pooled-CQR"], lw=1.6, ls="--", label="Winkler Score ($\\downarrow$)")
    ax.axhline(0.90, color="#333333", ls=":", lw=0.9)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Positivity Floor $\\eta$")
    ax.set_ylabel("Two-Sided Unit Coverage", color=PAL["DR-SurvUnit-CP"])
    ax2.set_ylabel("Winkler Score", color=PAL["Pooled-CQR"])
    ax.set_title("(b) Positivity Floor $\\eta$", pad=6)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="center left", fontsize=6.9)

    ax = axes[2]
    _clean_ax(ax)
    g = df_ab[df_ab["ablation"] == "alpha_target"].groupby("param")[["cov2", "cov1"]].mean().reset_index()
    nom = 1.0 - g["param"].to_numpy()
    ax.plot([0.78, 0.97], [0.78, 0.97], color="#444444", ls=":", lw=1.1, label="Ideal $y=x$")
    ax.plot(nom, g["cov2"], marker="o", color=PAL["DR-SurvUnit-CP"], lw=1.9, label="Two-Sided Unit Cov.")
    ax.plot(nom, g["cov1"], marker="s", color=PAL["IPCW-SurvUnit"], lw=1.7, ls="--", label="One-Sided Unit Cov.")
    ax.set_xlabel("Nominal Coverage $1 - \\alpha$")
    ax.set_ylabel("Empirical Unit Coverage")
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.78, 0.98)
    ax.set_title("(c) Nominal vs. Empirical Calibration", pad=6)
    ax.legend(loc="lower right", fontsize=6.9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig8_ablations.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clean Booktabs Three-Line Tables (ZERO vertical rules!)
# ---------------------------------------------------------------------------

def write_all_tables(df_cal, df_maint, df_off, df_bat, df_cov, df_dr, df_rt):
    # Table: Main censoring benchmark
    methods = [
        ("Native-Quantile", "Native Quantile"),
        ("Pooled-CQR", "Pooled-CQR"),
        ("CC-Unit-CQR", "CC-Unit-CQR"),
        ("CC-Unit-Stage", "CC-Unit-Stage"),
        ("CSA-Cutoff", "CSA-Cutoff~\\cite{candes2023conformalized}"),
        ("IPCW-SurvUnit-Sym", "IPCW-SurvUnit-Sym"),
        ("IPCW-SurvUnit", "IPCW-SurvUnit (Abl.)"),
        ("DR-SurvUnit-Global", "DR-SurvUnit-Global"),
        ("DR-SurvUnit-CP", "\\textbf{DR-SurvUnit-CP (Ours)}"),
    ]
    g = df_cal.groupby(["censor_rate", "method"])[["cov2_unit", "cov2_q10", "width2", "winkler2", "cov1_unit", "cov1_q10", "pinball1"]].mean()
    tail_p = df_cal.groupby("censor_rate")["tail_exceed_rate"].mean() if "tail_exceed_rate" in df_cal.columns else None
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Calibration performance averaged over 8 real-world benchmarks $\times$ 5 unit-level seeds (nominal $1-\alpha=0.90$) across right-censoring rates $c \in \{0\%, 20\%, 40\%, 60\%\}$, with empirical tail positivity exceedance $\hat{p}_{\mathrm{tail}} = \hat{\PP}(E_{\mathrm{test}}>\tau_{\mathrm{cal}})$ noted per censoring level. Best strictly proper Winkler Score ($\downarrow$) and one-sided Pinball Loss ($\downarrow$) per level are bolded.}",
        r"\label{tab:main_censoring}", r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}", r"\toprule",
        r" & & \multicolumn{4}{c}{Two-Sided 90\% Interval} & \multicolumn{3}{c}{One-Sided 90\% Lower Bound} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
        r"Cens. ($\hat{p}_{\mathrm{tail}}$) & Method & Unit Cov. & $q_{10}$ Cov. & Width & Winkler ($\downarrow$) & Unit Cov. & $q_{10}$ Cov. & Pinball ($\downarrow$) \\",
        r"\midrule",
    ]
    for ci, cr in enumerate([0.0, 0.20, 0.40, 0.60]):
        sub = g.loc[cr]
        bw, bp = sub["winkler2"].min(), sub["pinball1"].min()
        tp_str = f" ({tail_p.loc[cr]:.2f})" if tail_p is not None else ""
        for j, (mk, md) in enumerate(methods):
            if mk not in sub.index:
                continue
            r = sub.loc[mk]
            cs = f"{int(round(100*cr))}\\%{tp_str}" if j == 0 else ""
            ws = f"\\textbf{{{r['winkler2']:.1f}}}" if abs(r["winkler2"] - bw) < 1e-6 else f"{r['winkler2']:.1f}"
            ps = f"\\textbf{{{r['pinball1']:.2f}}}" if abs(r["pinball1"] - bp) < 1e-6 else f"{r['pinball1']:.2f}"
            lines.append(f"{cs} & {md} & {r['cov2_unit']:.3f} & {r['cov2_q10']:.3f} & {r['width2']:.1f} & {ws} & {r['cov1_unit']:.3f} & {r['cov1_q10']:.3f} & {ps} \\\\")
        if ci < 3:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    open(os.path.join(TAB_DIR, "tab_main_censoring.tex"), "w").write("\n".join(lines) + "\n")

    # Table: Per-dataset 60% heavy censoring (highlighting DR rescue over pure IPCW!)
    sub60 = df_cal[df_cal["censor_rate"] == 0.60].groupby(["dataset", "method"])[["cov2_unit", "winkler2"]].mean()
    ds_order = ["MIT", "HUST", "TJU", "XJTU", "FD001", "FD002", "FD003", "FD004"]
    ms4 = ["Pooled-CQR", "CC-Unit-CQR", "IPCW-SurvUnit", "DR-SurvUnit-CP"]
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Per-dataset calibration breakdown under heavy 60\% industrial right-censoring (5-seed mean, $1-\alpha=0.90$). Lowest two-sided Winkler Score per benchmark is bolded.}",
        r"\label{tab:per_dataset_60}", r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{Pooled-CQR} & \multicolumn{2}{c}{CC-Unit-CQR} & \multicolumn{2}{c}{IPCW-SurvUnit} & \multicolumn{2}{c}{\textbf{DR-SurvUnit-CP (Ours)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Dataset & Cov. & Winkler & Cov. & Winkler & Cov. & Winkler & Cov. & Winkler \\",
        r"\midrule",
    ]
    for i, d in enumerate(ds_order):
        bw = min(sub60.loc[(d, m), "winkler2"] for m in ms4)
        cells = []
        for m in ms4:
            cv, wk = sub60.loc[(d, m), "cov2_unit"], sub60.loc[(d, m), "winkler2"]
            ws = f"\\textbf{{{wk:.1f}}}" if abs(wk - bw) < 1e-6 else f"{wk:.1f}"
            cells.append(f"{cv:.3f} & {ws}")
        lines.append(f"{d} & " + " & ".join(cells) + r" \\")
        if i == 3:
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    means = df_cal[df_cal["censor_rate"] == 0.60].groupby("method")[["cov2_unit", "winkler2"]].mean()
    bm = min(means.loc[m, "winkler2"] for m in ms4)
    cells = [f"{means.loc[m,'cov2_unit']:.3f} & " + (f"\\textbf{{{means.loc[m,'winkler2']:.1f}}}" if abs(means.loc[m,"winkler2"] - bm) < 1e-6 else f"{means.loc[m,'winkler2']:.1f}") for m in ms4]
    lines.append(r"\textbf{Mean} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    open(os.path.join(TAB_DIR, "tab_per_dataset_60.tex"), "w").write("\n".join(lines) + "\n")

    # Table: Official C-MAPSS + 4 Battery fleets across 4 backbones
    b_order = ["Quantile-HGB", "Deep-Ensemble-MLP", "1D-CNN-GRU", "BiLSTM-Attn"]
    g_off = df_off.groupby(["backbone", "method"])[["final_cov2", "final_winkler2", "final_pinball1"]].mean()
    g_bat = df_bat.groupby(["backbone", "method"])[["cov2_unit", "winkler2", "pinball1"]].mean()
    mlist = [("Native-Quantile", "Native Quantile"), ("Pooled-CQR", "Pooled-CQR"), ("CC-Unit-CQR", "CC-Unit-CQR"), ("IPCW-SurvUnit", "IPCW-SurvUnit"), ("DR-SurvUnit-CP", "\\textbf{DR-SurvUnit-CP}")]
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Model-agnostic validation across four PHM backbones at 40\% censoring (3 seeds, $1-\alpha=0.90$): final-cycle evaluation on all 707 official right-censored NASA C-MAPSS test engines and trajectory evaluation across four battery fleets (383 cells).}",
        r"\label{tab:backbones_official}", r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & \multicolumn{3}{c}{Official C-MAPSS (707 Engines)} & \multicolumn{3}{c}{Four Battery Fleets (383 Cells)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Backbone & Method & Cov. & Winkler ($\downarrow$) & Pinball ($\downarrow$) & Cov. & Winkler ($\downarrow$) & Pinball ($\downarrow$) \\",
        r"\midrule",
    ]
    for bi, b in enumerate(b_order):
        bo_w = min(g_off.loc[(b, m), "final_winkler2"] for m, _ in mlist)
        bb_w = min(g_bat.loc[(b, m), "winkler2"] for m, _ in mlist)
        for j, (mk, md) in enumerate(mlist):
            ro, rb = g_off.loc[(b, mk)], g_bat.loc[(b, mk)]
            bs = b if j == 0 else ""
            ow = f"\\textbf{{{ro['final_winkler2']:.1f}}}" if abs(ro["final_winkler2"] - bo_w) < 1e-6 else f"{ro['final_winkler2']:.1f}"
            bw = f"\\textbf{{{rb['winkler2']:.1f}}}" if abs(rb["winkler2"] - bb_w) < 1e-6 else f"{rb['winkler2']:.1f}"
            lines.append(f"{bs} & {md} & {ro['final_cov2']:.3f} & {ow} & {ro['final_pinball1']:.2f} & {rb['cov2_unit']:.3f} & {bw} & {rb['pinball1']:.2f} \\\\")
        if bi < len(b_order) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    open(os.path.join(TAB_DIR, "tab_backbones_official.tex"), "w").write("\n".join(lines) + "\n")

    # Table: Strong static covariate (40/60/70%) + Dynamic CAR (40/60%) + Unobservable MNAR stress test (40%)
    cm_base = [
        ("Pooled-CQR", "Pooled-CQR"),
        ("CC-Unit-CQR", "CC-Unit-CQR"),
        ("IPCW-KM", "IPCW-KM"),
        ("IPCW-Cox", "IPCW-Cox"),
        ("DR-SurvUnit-KM", "DR-SurvUnit-KM"),
        ("DR-SurvUnit-Cox", "DR-SurvUnit-Cox"),
        ("DR-SurvUnit-DynCox", "\\textbf{DR-SurvUnit-DynCox (Ours)}"),
    ]
    g_cov = df_cov.groupby(["mechanism", "censor_rate", "method"])[["cov2_unit", "cov2_q10", "winkler2", "pinball1"]].mean()
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Stress tests across 8 benchmarks $\times$ 3 seeds: strong static covariate censoring (Cov-40\%--70\%), dynamic online health-triggered CAR censoring (CAR-40\%--60\%, satisfied by Eq.~\eqref{eq:car_assumption} and \texttt{DynCox}), and unobservable MNAR informative censoring (Inf-40\%, deliberately violating CAR).}",
        r"\label{tab:cov_extreme}", r"\footnotesize",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Regime & Method & Cov. & $q_{10}$ & Winkler ($\downarrow$) & Pinball ($\downarrow$) \\",
        r"\midrule",
    ]
    regimes = [
        ("strong_covariate", 0.40, "Cov-40\\%"),
        ("strong_covariate", 0.60, "Cov-60\\%"),
        ("strong_covariate", 0.70, "Cov-70\\%"),
        ("dynamic_health_car", 0.40, "CAR-40\\%"),
        ("dynamic_health_car", 0.60, "CAR-60\\%"),
        ("informative_state", 0.40, "Inf-40\\%"),
    ]
    active_regimes = [rg for rg in regimes if (rg[0], rg[1]) in g_cov.index]
    for ri, (mech, cr, rlbl) in enumerate(active_regimes):
        sub = g_cov.loc[(mech, cr)]
        bw, bp = sub["winkler2"].min(), sub["pinball1"].min()
        row_idx = 0
        for mk, md in cm_base:
            if mk not in sub.index:
                continue
            md_use = "\\textbf{DR-SurvUnit-Cox (Ours)}" if (mk == "DR-SurvUnit-Cox" and "DR-SurvUnit-DynCox" not in sub.index) else md
            r = sub.loc[mk]
            cs = rlbl if row_idx == 0 else ""
            ws = f"\\textbf{{{r['winkler2']:.1f}}}" if abs(r["winkler2"] - bw) < 1e-6 else f"{r['winkler2']:.1f}"
            ps = f"\\textbf{{{r['pinball1']:.2f}}}" if abs(r["pinball1"] - bp) < 1e-6 else f"{r['pinball1']:.2f}"
            lines.append(f"{cs} & {md_use} & {r['cov2_unit']:.3f} & {r['cov2_q10']:.3f} & {ws} & {ps} \\\\")
            row_idx += 1
        if ri < len(active_regimes) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    open(os.path.join(TAB_DIR, "tab_cov_extreme.tex"), "w").write("\n".join(lines) + "\n")

    # Table: Maintenance (alpha_risk = 0.05 & 0.10) using RESS Renewal-Reward Cost Rate CR_100!
    pols = [
        ("Point-Threshold", "Point Threshold ($\\hat{y}_t \\le L$)"),
        ("Native-q10-Policy", "Native $q_{0.10}$ Policy"),
        ("Pooled-CQR-Policy", "Pooled-CQR Policy"),
        ("CC-Unit-CRC", "CC-Unit-CRC"),
        ("IPCW-SurvUnit-CRC", "IPCW-SurvUnit-CRC"),
        ("DR-SurvUnit-CRC", "\\textbf{DR-SurvUnit-CRC (Ours)}"),
    ]
    g05 = df_maint[df_maint["alpha_risk"] == 0.05].groupby(["censor_rate", "policy"])[["failure_rate", "cost_rate_100", "mean_wasted_rul"]].mean()
    g10 = df_maint[df_maint["alpha_risk"] == 0.10].groupby(["censor_rate", "policy"])[["failure_rate", "cost_rate_100", "mean_wasted_rul"]].mean()
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Zero-snooping closed-loop predictive maintenance across 8 benchmarks $\times$ 5 seeds ($L_{\mathrm{lead}}=10$, $C_p=1$, $C_f=10$) under $\alpha_{\mathrm{risk}} \in \{0.05, 0.10\}$. Evaluated by empirical failure rate, Renewal-Reward Cost Rate per 100 useful cycles ($\mathrm{CR}_{100}$, $\downarrow$), and wasted RUL. Lowest $\mathrm{CR}_{100}$ among risk-compliant policies ($\text{Fail} \le \alpha_{\mathrm{risk}}$) is bolded.}",
        r"\label{tab:maintenance}", r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & \multicolumn{3}{c}{$\alpha_{\mathrm{risk}} = 0.05$} & \multicolumn{3}{c}{$\alpha_{\mathrm{risk}} = 0.10$} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Cens. & Policy & Fail Rate & $\mathrm{CR}_{100}$ ($\downarrow$) & Wasted RUL & Fail Rate & $\mathrm{CR}_{100}$ ($\downarrow$) & Wasted RUL \\",
        r"\midrule",
    ]
    for ci, cr in enumerate([0.0, 0.20, 0.40, 0.60]):
        s05, s10 = g05.loc[cr], g10.loc[cr]
        v05 = [s05.loc[p, "cost_rate_100"] for p, _ in pols if s05.loc[p, "failure_rate"] <= 0.05]
        v10 = [s10.loc[p, "cost_rate_100"] for p, _ in pols if s10.loc[p, "failure_rate"] <= 0.10]
        b05 = min(v05) if v05 else s05["cost_rate_100"].min()
        b10 = min(v10) if v10 else s10["cost_rate_100"].min()
        for j, (pk, pd_l) in enumerate(pols):
            r05, r10 = s05.loc[pk], s10.loc[pk]
            cs = f"{int(round(100*cr))}\\%" if j == 0 else ""
            c05s = f"\\textbf{{{r05['cost_rate_100']:.2f}}}" if (r05["failure_rate"] <= 0.05 and abs(r05["cost_rate_100"] - b05) < 1e-6) else f"{r05['cost_rate_100']:.2f}"
            c10s = f"\\textbf{{{r10['cost_rate_100']:.2f}}}" if (r10["failure_rate"] <= 0.10 and abs(r10["cost_rate_100"] - b10) < 1e-6) else f"{r10['cost_rate_100']:.2f}"
            lines.append(f"{cs} & {pd_l} & {r05['failure_rate']:.3f} & {c05s} & {r05['mean_wasted_rul']:.1f} & {r10['failure_rate']:.3f} & {c10s} & {r10['mean_wasted_rul']:.1f} \\\\")
        if ci < 3:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    open(os.path.join(TAB_DIR, "tab_maintenance.tex"), "w").write("\n".join(lines) + "\n")

    # Table: Runtime Ledger (v6 with DynCox)
    has_dyn = "dyn_cox_ms" in df_rt.columns
    col_spec = r"lrrrrrrr" if has_dyn else r"lrrrrrr"
    hdr = (
        r"Dataset & $K_{\mathrm{cal}}$ ($K_u$) & Rows & Cox (ms) & DynCox (ms) & DR-CP (ms) & DR-CRC (ms) & Online ($\mu$s/cyc) \\"
        if has_dyn else
        r"Dataset & $K_{\mathrm{cal}}$ ($K_u$) & Rows & Cox (ms) & DR-CP (ms) & DR-CRC (ms) & Online ($\mu$s/cyc) \\"
    )
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Measured wall-clock calibration and online deployment latency on a single CPU (Apple M4, 40\% censoring, $G=3$ causal stages).}",
        r"\label{tab:runtime}", r"\footnotesize",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}", r"\toprule",
        hdr,
        r"\midrule",
    ]
    for _, r in df_rt.iterrows():
        if has_dyn:
            lines.append(f"{r['dataset']} & {int(r['K_cal'])} ({int(r['K_unc'])}) & {int(r['rows']):,} & {r['cox_ms']:.1f} & {r['dyn_cox_ms']:.1f} & {r['dr_cp_ms']:.1f} & {r['dr_crc_ms']:.1f} & {r['online_us']:.2f} \\\\")
        else:
            lines.append(f"{r['dataset']} & {int(r['K_cal'])} ({int(r['K_unc'])}) & {int(r['rows']):,} & {r['cox_ms']:.1f} & {r['dr_cp_ms']:.1f} & {r['dr_crc_ms']:.1f} & {r['online_us']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    open(os.path.join(TAB_DIR, "tab_runtime.tex"), "w").write("\n".join(lines) + "\n")


def main():
    df_cal = pd.read_csv(os.path.join(RES_DIR, "main_calibration.csv"))
    df_maint = pd.read_csv(os.path.join(RES_DIR, "main_maintenance.csv"))
    df_off = pd.read_csv(os.path.join(RES_DIR, "official_cmapss_4backbones.csv"))
    df_bat = pd.read_csv(os.path.join(RES_DIR, "battery_4backbones.csv"))
    df_cov = pd.read_csv(os.path.join(RES_DIR, "covariate_and_extreme_censoring.csv"))
    df_dr = pd.read_csv(os.path.join(RES_DIR, "double_robustness_v4.csv"))
    df_conv = pd.read_csv(os.path.join(RES_DIR, "theorem2_3_convergence.csv"))
    df_ab = pd.read_csv(os.path.join(RES_DIR, "ablations_v4.csv"))
    df_rt = pd.read_csv(os.path.join(RES_DIR, "runtime_v4.csv"))
    with open(os.path.join(RES_DIR, "case_studies_v4.json")) as f:
        cases = json.load(f)

    plot_fig2_censoring_curves(df_cal)
    plot_fig3_double_robustness_and_convergence(df_dr, df_conv)
    plot_fig4_per_dataset_and_stage(df_cal)
    plot_fig5_backbones_and_extreme(df_off, df_bat, df_cov)
    plot_fig6_maintenance(df_maint, df_ab)
    plot_fig7_cases_and_ablations(cases, df_ab)

    write_all_tables(df_cal, df_maint, df_off, df_bat, df_cov, df_dr, df_rt)
    print("All 7 v4 vector PDF figures and 6 v4 booktabs tables generated cleanly!")


if __name__ == "__main__":
    main()
