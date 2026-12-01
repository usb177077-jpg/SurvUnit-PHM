"""Generate publication-grade Elsevier RESS Graphical Abstract (vector PDF + 300 DPI PNG, 2.5:1 landscape).

Supports both standalone `SurvUnit-PHM/` (`results/` -> `paper_outputs/`) and outer `ConformalPHM/`.
All quantitative panels are plotted directly from verified CSV archives with zero promotional hype.
"""
from __future__ import annotations

import glob
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_OUTER = os.path.abspath(os.path.join(_REPO, ".."))
if os.path.isdir(os.path.join(_REPO, "src")) and os.path.isdir(os.path.join(_REPO, "results")):
    _DEF_RES = os.path.join(_REPO, "results")
    _DEF_OUT = os.path.join(_REPO, "paper_outputs")
else:
    _cand_res = sorted(glob.glob(os.path.join(_OUTER, "*", "survunit_v5")))
    _cand_tex = sorted(glob.glob(os.path.join(_OUTER, "*", "main.tex")))
    _DEF_RES = _cand_res[0] if _cand_res else os.path.join(_REPO, "results")
    _DEF_OUT = os.path.dirname(_cand_tex[0]) if _cand_tex else os.path.join(_REPO, "paper_outputs")

RES_DIR = os.environ.get("SURVUNIT_RESULTS_DIR", _DEF_RES)
OUT_DIR = os.environ.get("SURVUNIT_GA_OUT_DIR", _DEF_OUT)
os.makedirs(OUT_DIR, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NPG = {
    "navy": "#2B4C7E",
    "cyan": "#4DBBD5",
    "teal": "#00A087",
    "coral": "#E64B35",
    "peach": "#F39B7F",
    "ochre": "#E18727",
    "taupe": "#7E6148",
    "steel": "#3C5488",
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "card": "#FAFBFD",
    "border": "#D6DEE8",
    "sky_bg": "#F1F5FA",
}


def _card(ax, x, y, w, h, accent, title, badge):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=NPG["card"], edgecolor=NPG["border"], linewidth=1.1, zorder=1
    )
    ax.add_patch(box)
    bar = FancyBboxPatch(
        (x + 0.006, y + h - 0.012), w - 0.012, 0.012,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        facecolor=accent, edgecolor="none", zorder=3
    )
    ax.add_patch(bar)
    hdr = FancyBboxPatch(
        (x + 0.004, y + h - 0.095), w - 0.008, 0.086,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=accent, alpha=0.10, edgecolor="none", zorder=2
    )
    ax.add_patch(hdr)
    ax.text(x + 0.018, y + h - 0.055, badge, fontsize=9.5, fontweight="bold",
            color="white", va="center", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc=accent, ec="none"), zorder=5)
    ax.text(x + 0.044, y + h - 0.055, title, fontsize=10.0, fontweight="bold",
            color=NPG["ink"], va="center", ha="left", zorder=5)


def main():
    df_cal = pd.read_csv(os.path.join(RES_DIR, "v19_main_calibration.csv"))
    df_maint = pd.read_csv(os.path.join(RES_DIR, "v19_main_maintenance.csv"))
    df_rt = pd.read_csv(os.path.join(RES_DIR, "v19_runtime.csv"))
    df_inf = pd.read_csv(os.path.join(RES_DIR, "v19_dataset_inference.csv"))

    lit_baselines = [
        "Native-Quantile", "Pooled-CQR", "CC-Unit-CQR", "CSA-Cutoff",
        "Adaptive-CSA", "Cell-Weighted-CP", "Sim-CP", "IPCW-SurvUnit",
    ]
    inf60 = df_inf[
        (np.isclose(df_inf["censor_rate"], 0.60))
        & (df_inf["metric"] == "norm_winkler2")
        & (df_inf["baseline"].isin(lit_baselines))
    ]
    min_wins = int(inf60["ds_wins_of_8"].min())
    max_psign = float(inf60["exact_signflip_p"].max())
    max_pholm = float(inf60["holm_adjusted_p"].max())

    c60 = df_cal[np.isclose(df_cal["censor_rate"], 0.60)]
    s60 = c60.groupby("method")["finite_norm_winkler2"].mean()
    cov_dr = float(c60[c60["method"] == "DR-SurvUnit-CP"]["cov2_unit"].mean())
    nw_dr = float(s60["DR-SurvUnit-CP"])
    nw_mpav = float(s60["Matched-PAV-IPCW"])
    nw_ip = float(s60["IPCW-SurvUnit"])
    nw_ac = float(s60["Adaptive-CSA"])
    nw_kmp = float(s60["KM-Prefix-Impute"])
    nw_cc = float(s60["CC-Unit-CQR"])

    m60 = df_maint[(np.isclose(df_maint["censor_rate"], 0.60)) & (np.isclose(df_maint["alpha_risk"], 0.05))]
    wc_viol = int(m60[m60["policy"] == "WC-PO-CRC"]["exceeds_target"].sum())
    dr_cr = float(m60[m60["policy"] == "DR-SurvUnit-CRC"]["cost_rate_100"].mean())
    ss_lo = float(df_rt["us_single_step_p50"].min())
    ss_hi = float(df_rt["us_single_step_p50"].max())
    cp_us = float(df_rt["us_cp_lookup_single_p50"].max())

    fig = plt.figure(figsize=(13.5, 5.4), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.952,
            "Doubly-Robust Martingale-Augmented Conformal Prognostics and Risk-Controlled Maintenance",
            ha="center", va="center", fontsize=11.9, fontweight="bold", color=NPG["ink"])
    ax.text(0.50, 0.908,
            "Observable Pre-Censoring Prefixes  |  Strict vs. Practical Partial-Identification Bridge  |  Dual Safe-Trigger Maintenance Control",
            ha="center", va="center", fontsize=8.3, color=NPG["muted"])

    # Card 1: Statistical & Physical Barriers
    _card(ax, 0.018, 0.125, 0.275, 0.745, NPG["coral"], "Right-Censored Fleet Barriers", "1")
    ax_s = fig.add_axes([0.040, 0.525, 0.232, 0.225])
    ax_s.set_facecolor("white")
    for sp in ("top", "right"):
        ax_s.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_s.spines[sp].set_color("#94A3B8")
        ax_s.spines[sp].set_linewidth(0.7)
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0.4, 4.6)
    ax_s.set_yticks([1, 2, 3, 4])
    ax_s.set_yticklabels(["Unit 4", "Unit 3", "Unit 2", "Unit 1"], fontsize=7.0, color=NPG["slate"])
    ax_s.set_xlabel("Operating Cycle $t$", fontsize=7.2, color=NPG["slate"])
    ax_s.tick_params(axis="x", labelsize=6.8)
    ax_s.axvspan(68, 100, color=NPG["coral"], alpha=0.07)
    ax_s.axvline(68, color=NPG["slate"], ls=":", lw=0.9)
    ax_s.text(70, 4.25, "$\\tau_{\\mathrm{train}}$", fontsize=7.2, fontweight="bold", color=NPG["ink"])
    ax_s.plot([0, 42], [4, 4], color=NPG["teal"], lw=2.2)
    ax_s.scatter([42], [4], s=26, color=NPG["teal"], zorder=5)
    ax_s.text(45, 4, "EOL ($\\Delta=1$)", fontsize=6.6, va="center", color=NPG["teal"], fontweight="bold")
    ax_s.plot([0, 56], [3, 3], color=NPG["ochre"], lw=2.2)
    ax_s.plot([56, 86], [3, 3], color=NPG["ochre"], lw=1.3, ls="--")
    ax_s.plot([56, 56], [2.75, 3.25], color=NPG["ochre"], lw=1.6)
    ax_s.text(35, 2.55, "Safe trigger ($\\Delta=0$)", fontsize=6.4, color=NPG["ochre"], fontweight="bold", ha="center")
    ax_s.plot([0, 76], [2, 2], color=NPG["coral"], lw=2.2)
    ax_s.plot([76, 95], [2, 2], color=NPG["coral"], lw=1.3, ls="--")
    ax_s.plot([76, 76], [1.75, 2.25], color=NPG["coral"], lw=1.6)
    ax_s.plot([0, 32], [1, 1], color=NPG["teal"], lw=2.2)
    ax_s.scatter([32], [1], s=26, color=NPG["teal"], zorder=5)
    ax_s.set_title("Pilot-Frozen Censored Trajectories", fontsize=7.6, fontweight="bold", color=NPG["ink"], pad=4)

    bullets_1 = [
        ("Serial Dependence:", "Cycle pooling violates unit exchangeability."),
        ("Length Bias (Prop. 1):", "Homogeneous censoring biases CC $E$ downward."),
        ("Empirical Fallback:", "Unattained CDF yields $+\\infty$ on unbounded targets."),
        ("Small-$K_u$ CRC Collapse:", "Discarding $\\Delta=0$ forces cycle-1 shutdown."),
    ]
    for idx, (b_head, b_txt) in enumerate(bullets_1):
        yy = 0.425 - idx * 0.072
        ax.add_patch(FancyBboxPatch((0.032, yy - 0.024), 0.246, 0.056,
                     boxstyle="round,pad=0.004,rounding_size=0.010",
                     facecolor="white", edgecolor="#E2E8F0", lw=0.75, zorder=3))
        ax.text(0.042, yy + 0.004, b_head, fontsize=7.4, fontweight="bold", color=NPG["coral"], va="center", zorder=4)
        ax.text(0.042, yy - 0.015, b_txt, fontsize=6.7, color=NPG["slate"], va="center", zorder=4)

    # Card 2: Core Statistical & Maintenance Architecture
    _card(ax, 0.320, 0.125, 0.335, 0.745, NPG["navy"], "DR-SurvUnit & Dual PO-CRC", "2")
    blocks_2 = [
        (NPG["teal"], "Observable Pre-Censoring Prefix Constraint",
         "5-fold cross-fitted KM / Cox / CAR DynCox + ExtraTrees DML\nPredictable prefix clipping across all at-risk units $T_k \\geq u$"),
        (NPG["navy"], "Strict vs. Practical Mode Bridge (Thm. 3–4, Cor. 1)",
         "Strict Mode ($\\inf\\emptyset=+\\infty$): fixed-grid/horizon finite-sample/asymptotic validity\nPractical Mode: finite fallback + shrunk stages ($G=3, \\kappa=12$)"),
        (NPG["cyan"], "Dual Partial-Observability Maintenance (Thm. 5a–5b)",
         "WC-PO-CRC: Finite-sample truncated risk $\\leq\\alpha_{\\mathrm{risk}}$ ($+\\underline{R}_{\\min}$ uncond.)\nDR-SurvUnit-CRC: CAR martingale efficiency on uncapped physical RUL"),
        (NPG["ochre"], "Orthogonal Shift & Conservative-LP MNAR (Thm. 6–8)",
         "$\\mathrm{DR}^2$-Shift double orthogonality + disjoint target-pool evaluation\nSingle-step sharp / longitudinal upper MNAR LP & integer landmarks"),
    ]
    for idx, (col, head, body) in enumerate(blocks_2):
        yy = 0.715 - idx * 0.155
        ax.add_patch(FancyBboxPatch((0.336, yy - 0.088), 0.303, 0.128,
                     boxstyle="round,pad=0.005,rounding_size=0.012",
                     facecolor="white", edgecolor=col, alpha=0.95, lw=1.05, zorder=3))
        ax.add_patch(FancyBboxPatch((0.336, yy + 0.006), 0.303, 0.034,
                     boxstyle="round,pad=0.002,rounding_size=0.008",
                     facecolor=col, alpha=0.12, edgecolor="none", zorder=4))
        ax.text(0.348, yy + 0.022, head, fontsize=7.5, fontweight="bold", color=NPG["ink"], va="center", zorder=5)
        ax.text(0.348, yy - 0.039, body, fontsize=6.8, color=NPG["slate"], va="center", linespacing=1.35, zorder=5)

    # Card 3: Pilot-Frozen Empirical Evidence
    _card(ax, 0.682, 0.125, 0.300, 0.745, NPG["teal"], "Pilot-Frozen Results (8 Fleets)", "3")
    ax_b = fig.add_axes([0.752, 0.468, 0.215, 0.288])
    ax_b.set_facecolor("white")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_b.spines[sp].set_color("#94A3B8")
        ax_b.spines[sp].set_linewidth(0.7)
    m_names = ["IPCW-\nSurvUnit", "CC-Unit-\nCQR", "Adaptive-\nCSA", "KM-Prefix-\nImpute", "DR-SurvUnit\n(Practical)", "Matched-PAV\nIPCW ($\\hat{m}\\equiv 0$)"]
    m_vals = [nw_ip, nw_cc, nw_ac, nw_kmp, nw_dr, nw_mpav]
    m_cols = [NPG["teal"], NPG["ochre"], NPG["taupe"], NPG["steel"], NPG["navy"], "#7B61FF"]
    y_pos = np.arange(len(m_names))
    ax_b.barh(y_pos, m_vals, height=0.62, color=m_cols, alpha=0.88, edgecolor="none")
    for yi, v in zip(y_pos, m_vals):
        is_dr = (m_names[yi].startswith("DR-SurvUnit"))
        ax_b.text(v + 0.022, yi, f"{v:.3f}", va="center", ha="left",
                  fontsize=6.9, fontweight="bold" if is_dr else "normal",
                  color=NPG["navy"] if is_dr else NPG["slate"])
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(m_names, fontsize=6.4, fontweight="bold", color=NPG["ink"])
    ax_b.set_xlim(0.0, 1.72)
    ax_b.tick_params(axis="x", labelsize=6.6)
    ax_b.set_xlabel("Train-Normalized Winkler $\\mathrm{NW}$ ($\\downarrow$)", fontsize=6.9, color=NPG["slate"], labelpad=3)
    ax_b.set_title("60% Pilot-Frozen Censoring", fontsize=7.6, fontweight="bold", color=NPG["ink"], pad=4)

    kpis = [
        (NPG["navy"], f"$\\mathrm{{NW}}$ = {nw_dr:.3f}, $\\mathrm{{Cov}}_2$ = {cov_dr:.3f} at 60%",
         f"{min_wins}/8 wins vs. 8 literature baselines ($p_{{\\mathrm{{sign}}}}={max_psign:.4f}, p_{{\\mathrm{{Holm}}}}={max_pholm:.4f}$)"),
        (NPG["teal"], "Dual Maintenance Trade-Off (Uncapped RUL)",
         f"WC-PO-CRC: {wc_viol}/40 split violations  |  DR-CRC: $\\mathrm{{CR}}_{{100}}={dr_cr:.2f}$"),
        (NPG["ochre"], "Verified 3-Stage Single-Step Latency",
         f"Raw→Out P50: {ss_lo:.0f}–{ss_hi:.0f} $\\mu$s  |  Lookup P50: ≤{cp_us:.2f} $\\mu$s"),
    ]
    for idx, (col, k_head, k_sub) in enumerate(kpis):
        yy = 0.332 - idx * 0.084
        ax.add_patch(FancyBboxPatch((0.696, yy - 0.025), 0.272, 0.064,
                     boxstyle="round,pad=0.004,rounding_size=0.010",
                     facecolor=NPG["sky_bg"] if idx == 0 else "white",
                     edgecolor=col, lw=0.95, zorder=3))
        ax.text(0.707, yy + 0.013, k_head, fontsize=7.25, fontweight="bold", color=col, va="center", zorder=4)
        ax.text(0.707, yy - 0.011, k_sub, fontsize=6.45, color=NPG["slate"], va="center", zorder=4)

    for x0, x1 in [(0.296, 0.317), (0.658, 0.679)]:
        arr = FancyArrowPatch((x0, 0.50), (x1, 0.50), arrowstyle="-|>,head_length=6,head_width=4",
                              color=NPG["navy"], lw=1.6, zorder=8)
        ax.add_patch(arr)

    ax.add_patch(FancyBboxPatch((0.018, 0.022), 0.964, 0.072,
                 boxstyle="round,pad=0.005,rounding_size=0.012",
                 facecolor=NPG["sky_bg"], edgecolor=NPG["navy"], alpha=0.9, lw=0.9, zorder=2))
    ax.text(0.50, 0.058,
            "Benchmarked on 383 Li-ion Battery Cells (MIT, HUST, TJU, XJTU) + 1,416 NASA C-MAPSS Turbofans (Isolated Native & Pilot-Frozen)  •  56/56 Unit Tests",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=NPG["navy"], zorder=4)

    pdf_path = os.path.join(OUT_DIR, "Graphical_Abstract_RESS.pdf")
    png_path = os.path.join(OUT_DIR, "Graphical_Abstract_RESS.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Graphical Abstract generated: {pdf_path} & {png_path}")


if __name__ == "__main__":
    main()
