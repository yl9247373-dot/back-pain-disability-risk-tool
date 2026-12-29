"""
Digital Health (SAGE) Streamlined PAF-Free Figure Generator & 300-PPI Submission Packager

Generates two dedicated PAF-free figures for the focused Digital Health manuscript:
  1. Fig5_DH_SDoH_Algorithmic_Fairness_Audit.{png,pdf}
       Panel A: Subgroup IPCW AUROC (95% CI) across 10 demographic & SDoH strata (CHARLS, HRS, ELSA)
       Panel B: Pre- vs Post-Recalibration Calibration Intercepts in HRS & ELSA (±0.20 band)
       Panel C: Actionable Subgroup Threshold Safeguard (20% vs 15% cutoff) for underestimated strata
                (US adults aged 50-64 yr and English men: FNR, Sensitivity, and FPR shifts)
  2. Fig6_DH_Digital_Primary_Care_Workflow.{png,pdf}
       PAF-free 3-step digital triage & open-source calculator workflow diagram with verified linear SHAP
       contributor shares, country recalibration equations, calibrated risk tiers, and built-in equity alerts.

Packages all 6 Main Figures (Figure_1..6.jpg) + 2 Supplementary Figures (Supplementary_Figure_S1..S2.jpg)
at RGB 300 PPI, 19.00 cm width inside results/figures/Digital_Health_300ppi/.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = PROJECT_ROOT / "results" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
DH_DIR = FIG_DIR / "Digital_Health_300ppi"
DH_DIR.mkdir(parents=True, exist_ok=True)

COHORT_COLORS = {
    "CHARLS (China)": "#0072B2",
    "HRS (USA)": "#D55E00",
    "ELSA (England)": "#009E73",
}


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10.8,
            "axes.titlesize": 11.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 10.3,
            "ytick.labelsize": 10.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 10.0,
            "pdf.fonttype": 42,
            "figure.dpi": 300,
        }
    )


def plot_fig5_fairness_audit() -> Path:
    set_pub_style()
    df_fair = pd.read_csv(TAB_DIR / "Table5_Algorithmic_Fairness_SDoH_Audit.csv")

    fig = plt.figure(figsize=(10.2, 8.9), facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.48, 0.92], width_ratios=[1.08, 1.0], hspace=0.38, wspace=0.16
    )

    strata_order = [
        ("Sex", "Female", "Female"),
        ("Sex", "Male", "Male"),
        ("Age Group", "Middle-aged (50-64 years)", "Age 50–64 yr"),
        ("Age Group", "Older adults (>=65 years)", "Age ≥65 yr"),
        ("Education (SDoH)", "Less than upper secondary", "Edu: Below upper sec."),
        ("Education (SDoH)", "Upper secondary or tertiary", "Edu: Upper sec./tert."),
        ("Living Arrangement (SDoH)", "Living alone", "Living alone"),
        ("Living Arrangement (SDoH)", "Living with others", "Living with others"),
        ("Marital Status (SDoH)", "Unmarried or widowed", "Unmarried / widowed"),
        ("Marital Status (SDoH)", "Married or partnered", "Married / partnered"),
    ]
    yb = np.arange(len(strata_order))[::-1]

    # ------------------------------------------------------------------
    # Panel A: Subgroup IPCW AUROC (95% CI)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    for i_sep in [1.5, 3.5, 5.5, 7.5]:
        ax_a.axhline(i_sep, color="#E2E8F0", ls="-", lw=0.8, zorder=0)
    ax_a.axvline(0.70, color="#64748B", ls="--", lw=1.0, zorder=1)

    cohort_map = [
        ("CHARLS Internal Test (China)", "CHARLS (China)", 0.24, "o"),
        ("HRS External (USA)", "HRS (USA)", 0.0, "s"),
        ("ELSA External (England)", "ELSA (England)", -0.24, "^"),
    ]
    for full_c, short_c, off, mk in cohort_map:
        sub = df_fair[df_fair["Cohort"] == full_c]
        color = COHORT_COLORS[short_c]
        for idx_s, (axis_k, sname, _) in enumerate(strata_order):
            m = sub[(sub["SDoH_Axis"] == axis_k) & (sub["Subgroup"] == sname)]
            if len(m) == 0:
                continue
            r = m.iloc[0]
            pt = float(r["AUROC"])
            ci_str = str(r["AUROC_95CI"]).split("(")[1].rstrip(")")
            lo, hi = [float(x) for x in ci_str.split("-")]
            ax_a.errorbar(
                pt,
                yb[idx_s] + off,
                xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
                fmt=mk,
                color=color,
                markersize=5.0,
                elinewidth=1.3,
                capsize=2.4,
                label=short_c.split(" ")[0] if idx_s == 0 else None,
                zorder=4,
            )

    ax_a.set_yticks(yb)
    ax_a.set_yticklabels([lbl for _, _, lbl in strata_order], fontsize=10.2)
    ax_a.set_xlim(0.48, 0.87)
    ax_a.set_ylim(-1.65, 9.65)
    ax_a.set_xlabel("Subgroup IPCW 4-Year AUROC (95% CI)")
    ax_a.set_title("A. Subgroup Discrimination Across SDoH Strata", loc="left", pad=8)
    ax_a.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.8)
    ax_a.grid(axis="x", ls=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel B: Pre- vs Post-Recalibration Calibration Intercepts
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    for i_sep in [1.5, 3.5, 5.5, 7.5]:
        ax_b.axhline(i_sep, color="#E2E8F0", ls="-", lw=0.8, zorder=0)
    ax_b.axvline(0.0, color="#1E293B", ls="--", lw=1.1, zorder=1)
    ax_b.axvspan(-0.20, 0.20, color="#E6F7F2", alpha=0.85, zorder=0)

    ext_cfg = [
        ("HRS External (USA)", "HRS", 0.17, "#D55E00"),
        ("ELSA External (England)", "ELSA", -0.17, "#009E73"),
    ]
    for full_c, short_c, off, color in ext_cfg:
        sub = df_fair[df_fair["Cohort"] == full_c]
        for idx_s, (axis_k, sname, _) in enumerate(strata_order):
            m = sub[(sub["SDoH_Axis"] == axis_k) & (sub["Subgroup"] == sname)]
            if len(m) == 0:
                continue
            r = m.iloc[0]
            ipre, ipost = float(r["Pre_Recal_Intercept"]), float(r["Post_Recal_Intercept"])
            yp = yb[idx_s] + off
            ax_b.plot([ipre, ipost], [yp, yp], color=color, lw=1.5, alpha=0.85, zorder=2)
            ax_b.scatter(
                ipre, yp, marker="s", s=40, facecolor="white", edgecolor=color, lw=1.4,
                label=f"{short_c} Pre" if idx_s == 0 else None, zorder=4,
            )
            ax_b.scatter(
                ipost, yp, marker="o", s=44, facecolor=color, edgecolor="white", lw=0.5,
                label=f"{short_c} Post" if idx_s == 0 else None, zorder=5,
            )

    # Callout annotations on the two underestimated strata
    ax_b.annotate("+0.451", xy=(0.451, 7 + 0.17), xytext=(0.49, 7.14),
                  fontsize=9.3, fontweight="bold", color="#D55E00", va="center")
    ax_b.annotate("+0.409", xy=(0.409, 8 - 0.17), xytext=(0.45, 7.92),
                  fontsize=9.3, fontweight="bold", color="#009E73", va="center")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(["" for _ in strata_order])
    ax_b.set_xlim(-1.25, 0.80)
    ax_b.set_ylim(-1.65, 9.65)
    ax_b.set_xlabel("Calibration Intercept (0 = Ideal; Shaded ±0.20 Band)")
    ax_b.set_title("B. Calibration Intercept Shift (Pre vs Post)", loc="left", pad=8)
    ax_b.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.8)
    ax_b.grid(axis="x", ls=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel C: Actionable 15% Equity Safeguard for Underestimated Strata
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, :])
    groups = [
        "HRS (USA): Age 50–64 yr\n(Post-Recal Intercept +0.451)",
        "ELSA (England): Men\n(Post-Recal Intercept +0.409)",
    ]
    x = np.arange(len(groups))
    w = 0.14

    # Verified exact IPCW metrics from Table 5 and Supplementary Methods S1
    fnr_20 = [76.5, 68.8]
    fnr_15 = [60.1, 53.0]
    sens_20 = [23.5, 31.2]
    sens_15 = [39.9, 47.0]
    fpr_20 = [4.4, 9.6]
    fpr_15 = [8.9, 16.8]

    bars = [
        (x - 2.5 * w, fnr_20, "#FCA5A5", "#B91C1C", "FNR at 20% cutoff", "//"),
        (x - 1.5 * w, fnr_15, "#DC2626", "#7F1D1D", "FNR at 15% safeguard", None),
        (x - 0.3 * w, sens_20, "#93C5FD", "#1D4ED8", "Sensitivity at 20% cutoff", "//"),
        (x + 0.7 * w, sens_15, "#0072B2", "#004C78", "Sensitivity at 15% safeguard", None),
        (x + 1.9 * w, fpr_20, "#CBD5E1", "#475569", "FPR at 20% cutoff", "//"),
        (x + 2.9 * w, fpr_15, "#64748B", "#334155", "FPR at 15% safeguard", None),
    ]
    for pos, vals, fc, ec, lbl, hatch in bars:
        b = ax_c.bar(pos, vals, width=w * 0.92, facecolor=fc, edgecolor=ec, lw=1.0, hatch=hatch, label=lbl, zorder=3)
        for rect, v in zip(b, vals):
            ax_c.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.1,
                fontweight="bold" if hatch is None else "normal",
                color="#1E293B",
            )

    # Highlight net FNR reduction badges
    ax_c.annotate(
        "FNR −16.4 pp\n(FPR +4.5 pp)",
        xy=(x[0] - 1.5 * w, 62.0), xytext=(x[0] - 0.05, 86.0),
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.9),
    )
    ax_c.annotate(
        "FNR −15.8 pp\n(FPR +7.2 pp)",
        xy=(x[1] - 1.5 * w, 55.0), xytext=(x[1] - 0.05, 86.0),
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.9),
    )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(groups, fontsize=10.5, fontweight="bold")
    ax_c.set_ylim(0, 102)
    ax_c.set_ylabel("Classification Rate (%)")
    ax_c.set_title("C. Digital Equity Safeguard: Lowering Action Threshold From 20% to 15% in Underestimated Strata", loc="left", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=9.8)
    ax_c.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    out_base = FIG_DIR / "Fig5_DH_SDoH_Algorithmic_Fairness_Audit"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Fig5_DH] Saved {out_base.name}.png & .pdf")
    return out_base.with_suffix(".png")


def _draw_card(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.012, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(p)


def _draw_header(ax, x, y, w, h, title, fc, fontsize=10.6, zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=fc, edgecolor="none", zorder=zorder
    )
    ax.add_patch(p)
    ax.text(x + w / 2.0, y + h / 2.0, title, ha="center", va="center",
            color="white", fontsize=fontsize, fontweight="bold", zorder=zorder + 1)


def _draw_arrow(ax, x1, y1, x2, y2, color="#3B4A5A", lw=2.4):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=7.5,head_width=5.0",
            color=color, linewidth=lw, zorder=5, mutation_scale=1.0
        )
    )


def plot_fig6_digital_workflow() -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "figure.dpi": 300,
        }
    )

    fig = plt.figure(figsize=(15.4, 8.8), facecolor="white")
    ax = fig.add_axes([0.008, 0.008, 0.984, 0.984])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    NAVY, BLUE, GREEN, AMBER, RED, SLATE = "#1B3A5C", "#0072B2", "#008B64", "#B87300", "#C84B00", "#2E3B4E"
    TEXT_DARK, TEXT_MUTED = "#1E293B", "#475569"

    # Top Title Banner
    _draw_card(ax, 0.010, 0.908, 0.980, 0.082, fc=NAVY, ec="none", lw=0, radius=0.010)
    ax.text(
        0.50, 0.961,
        "Open-Source Non-Invasive Digital Risk Tool for 4-Year Functional Disability in Back Pain",
        ha="center", va="center", color="white", fontsize=14.0, fontweight="bold", zorder=4,
    )
    ax.text(
        0.50, 0.927,
        "Validated across N = 14,990 adults aged ≥50 years in China (CHARLS), the United States (HRS), and England (ELSA) under competing mortality",
        ha="center", va="center", color="#DCE8F5", fontsize=10.3, zorder=4,
    )

    # STEP 1
    s1_x, s1_y, s1_w, s1_h = 0.010, 0.285, 0.275, 0.600
    _draw_card(ax, s1_x, s1_y, s1_w, s1_h, fc="#F5F9FC", ec=NAVY, lw=1.6)
    _draw_header(ax, s1_x + 0.008, s1_y + s1_h - 0.064, s1_w - 0.016, 0.056, "STEP 1: 2–3 min Digital Intake", NAVY, fontsize=11.0)

    ax.text(s1_x + 0.016, 0.798, "Target Primary Care Population", fontsize=10.4, fontweight="bold", color=NAVY, va="top")
    ax.text(
        s1_x + 0.016, 0.768,
        "• Adults ≥50 yr with back or waist pain\n• Independent or mild BADL (≤1 of 5 items)",
        fontsize=9.3, color=TEXT_DARK, va="top", linespacing=1.45,
    )
    ax.plot([s1_x + 0.016, s1_x + s1_w - 0.016], [0.700, 0.700], color="#CBD5E1", lw=1.0, zorder=3)

    ax.text(s1_x + 0.016, 0.684, "Rapid 10-Feature Digital Screen", fontsize=10.4, fontweight="bold", color=BLUE, va="top")
    ax.text(s1_x + 0.016, 0.656, "Raw AUROC: 0.716–0.750 across 3 countries", fontsize=8.8, style="italic", color=TEXT_MUTED, va="top")
    ax.text(
        s1_x + 0.016, 0.625,
        "1. Age & self-rated general health\n"
        "2. Depressive symptoms (CES-D)\n"
        "3. Chair-rise & stair-climbing difficulty\n"
        "4. Bilateral max handgrip strength (kg)\n"
        "5. Arthritis & chronic disease count\n"
        "6. Mild BADL (1/5) & 4-item IADL count",
        fontsize=9.1, color=TEXT_DARK, va="top", linespacing=1.45,
    )
    _draw_card(ax, s1_x + 0.014, 0.302, s1_w - 0.028, 0.146, fc="#E8F1F8", ec="#94B8D7", lw=1.1, radius=0.008)
    ax.text(s1_x + 0.024, 0.435, "No Blood Tests or MRI Needed", fontsize=9.6, fontweight="bold", color=NAVY, va="top")
    ax.text(
        s1_x + 0.024, 0.405,
        "• Full 25-feature option: AUROC 0.718–0.763\n"
        "  (Δ +0.037 to +0.070 vs 5-var baseline)\n"
        "• Venous CRP, HbA1c, Hb & cystatin C\n"
        "  added no gain (P = 0.209 fasting-only)",
        fontsize=8.6, color=TEXT_DARK, va="top", linespacing=1.38,
    )

    # STEP 2 (PAF-FREE! Verified Linear SHAP shares only!)
    s2_x, s2_y, s2_w, s2_h = 0.312, 0.285, 0.268, 0.600
    _draw_card(ax, s2_x, s2_y, s2_w, s2_h, fc="#F4FAFD", ec=BLUE, lw=1.6)
    _draw_header(ax, s2_x + 0.008, s2_y + s2_h - 0.064, s2_w - 0.016, 0.056, "STEP 2: Local Recalibration & SHAP", BLUE, fontsize=10.8)

    ax.text(s2_x + 0.016, 0.798, "2-Parameter Logistic Recalibration", fontsize=10.2, fontweight="bold", color=BLUE, va="top")
    ax.text(
        s2_x + 0.016, 0.768,
        "Corrects 3×3 incidence-driven drift across\ncountries (post-recal intercepts −0.002 to 0.000):",
        fontsize=8.8, color=TEXT_DARK, va="top", linespacing=1.38,
    )
    chips = [
        (0.654, "China (CHARLS)", "Native (α = 0.00, β = 1.00) | 4-yr CIF 13.95%", "#EBF5FB", "#0072B2"),
        (0.588, "United States (HRS)", "α = −0.79, β = 0.93 | CIF 10.44% (8.5% death)", "#FFF3EB", "#D55E00"),
        (0.522, "England (ELSA)", "α = −0.36, β = 0.90 | CIF 13.44% (W4 14.0%)", "#EAF8F2", "#008B64"),
    ]
    for cy, cname, cdesc, cbg, cedge in chips:
        _draw_card(ax, s2_x + 0.014, cy, s2_w - 0.028, 0.056, fc=cbg, ec=cedge, lw=1.1, radius=0.007)
        ax.text(s2_x + 0.023, cy + 0.039, cname, fontsize=9.0, fontweight="bold", color=cedge, va="center")
        ax.text(s2_x + 0.023, cy + 0.015, cdesc, fontsize=8.3, color=TEXT_DARK, va="center")

    _draw_card(ax, s2_x + 0.014, 0.302, s2_w - 0.028, 0.204, fc="#FFFFFF", ec="#94B8D7", lw=1.1, radius=0.008)
    ax.text(s2_x + 0.024, 0.493, "Real-Time Individual Linear SHAP", fontsize=9.8, fontweight="bold", color=NAVY, va="top")
    ax.text(
        s2_x + 0.024, 0.464,
        "Open-source calculator explains each patient's\nscore via top cross-national SHAP drivers:",
        fontsize=8.6, color=TEXT_MUTED, va="top", linespacing=1.32,
    )
    ax.text(
        s2_x + 0.024, 0.412,
        "• Lower-limb chair/stairs (SHAP 11.7%–13.6%)\n"
        "• Depressive symptoms (SHAP 9.7%–10.0%)\n"
        "• Max handgrip strength (SHAP 6.0%–7.1%)\n"
        "• Comorbid arthritis & SRH (SHAP 11.8%–15.9%)",
        fontsize=8.7, color=TEXT_DARK, va="top", linespacing=1.42,
    )

    # STEP 3
    s3_x, s3_y, s3_w, s3_h = 0.607, 0.285, 0.383, 0.600
    _draw_card(ax, s3_x, s3_y, s3_w, s3_h, fc="#FAFAFA", ec=SLATE, lw=1.6)
    _draw_header(ax, s3_x + 0.008, s3_y + s3_h - 0.064, s3_w - 0.016, 0.056, "STEP 3: Calibrated Risk Tiers & WHO ICOPE Care", SLATE, fontsize=11.0)

    t1_y, t1_h = 0.654, 0.152
    _draw_card(ax, s3_x + 0.014, t1_y, s3_w - 0.028, t1_h, fc="#EDF9F4", ec=GREEN, lw=1.4, radius=0.008)
    _draw_header(ax, s3_x + 0.022, t1_y + t1_h - 0.038, 0.132, 0.029, "LOW (<10%)", GREEN, fontsize=9.1)
    ax.text(s3_x + s3_w - 0.024, t1_y + t1_h - 0.023, "43%–63% share | Obs. 4.6%–5.8%",
            fontsize=8.9, fontweight="bold", color=GREEN, ha="right", va="center")
    ax.text(
        s3_x + 0.024, t1_y + 0.100,
        "• Reassurance, active self-care & home walking/stretching\n"
        "• Routine periodic review (NPV 94.2%–95.4% across 3 countries)\n"
        "• Avoid low-value spinal MRI, opioids, or specialist workup",
        fontsize=8.7, color=TEXT_DARK, va="top", linespacing=1.40,
    )

    t2_y, t2_h = 0.478, 0.162
    _draw_card(ax, s3_x + 0.014, t2_y, s3_w - 0.028, t2_h, fc="#FFF9EB", ec=AMBER, lw=1.4, radius=0.008)
    _draw_header(ax, s3_x + 0.022, t2_y + t2_h - 0.038, 0.152, 0.029, "MODERATE (10–19.9%)", AMBER, fontsize=8.8)
    ax.text(s3_x + s3_w - 0.024, t2_y + t2_h - 0.023, "24%–34% share | Obs. 13.5%–15.3%",
            fontsize=8.8, fontweight="bold", color=AMBER, ha="right", va="center")
    ax.text(
        s3_x + 0.024, t2_y + 0.110,
        "• Progressive lower-limb resistance & sit-to-stand training\n"
        "• Arthritis control, brief mood follow-up & 1–2 yr re-check\n"
        "• Broad-screening cutoff (≥15%): captures 55%–63% of cases\n"
        "  (229–364/1,000 referred; NNE 3.87–4.13; spares 584–724)",
        fontsize=8.6, color=TEXT_DARK, va="top", linespacing=1.36,
    )

    t3_y, t3_h = 0.302, 0.162
    _draw_card(ax, s3_x + 0.014, t3_y, s3_w - 0.028, t3_h, fc="#FFF2EC", ec=RED, lw=1.5, radius=0.008)
    _draw_header(ax, s3_x + 0.022, t3_y + t3_h - 0.038, 0.132, 0.029, "HIGH (≥20%)", RED, fontsize=9.1)
    ax.text(s3_x + s3_w - 0.024, t3_y + t3_h - 0.023, "14%–23% share | Obs. 29.2%–30.3%",
            fontsize=8.9, fontweight="bold", color=RED, ha="right", va="center")
    ax.text(
        s3_x + 0.024, t3_y + 0.110,
        "• Priority multidisciplinary WHO ICOPE referral: strength/balance\n"
        "  rehab, integrated depression care & home-hazard modification\n"
        "• Clinic ledger (per 1,000): 139–226 referred (~1 in 3 disabled;\n"
        "  NNE 3.30–3.43), sparing 703–797 event-free adults",
        fontsize=8.6, color=TEXT_DARK, va="top", linespacing=1.36,
    )

    _draw_arrow(ax, s1_x + s1_w + 0.003, 0.585, s2_x - 0.003, 0.585, color=NAVY, lw=2.6)
    _draw_arrow(ax, s2_x + s2_w + 0.003, 0.585, s3_x - 0.003, 0.585, color=BLUE, lw=2.6)

    # BOTTOM BANNERS (PAF-FREE!)
    b_y, b_h = 0.018, 0.236
    _draw_card(ax, 0.010, b_y, 0.482, b_h, fc="#F8FAFC", ec="#64748B", lw=1.4)
    _draw_header(ax, 0.018, b_y + b_h - 0.044, 0.466, 0.036, "Primary Care Health-System Integration Across Three Countries", "#334155", fontsize=10.0)
    ax.text(
        0.024, b_y + 0.178,
        "• China (Community Health Centers & Township Clinics): Embed in Basic Public\n"
        "  Health ≥65 yr annual exams (+ 50–64 yr triage); use pictographic, nurse-led\n"
        "  exercise & mood modules suited for low-literacy populations (92.9% < upper sec.).\n"
        "• United States (Primary Care & Medicare Annual Wellness Visits): Link digital tiers\n"
        "  to covered outpatient PT, behavioral health & outreach for living alone (22.8%).\n"
        "• England (NHS Primary Care Networks): Pair with Electronic Frailty Index (eFI)\n"
        "  in GP musculoskeletal visits for physiotherapy & social prescribing (24.6% alone).",
        fontsize=8.6, color=TEXT_DARK, va="top", linespacing=1.38,
    )

    _draw_card(ax, 0.508, b_y, 0.482, b_h, fc="#FDF8F6", ec="#9A3412", lw=1.4)
    _draw_header(ax, 0.516, b_y + b_h - 0.044, 0.466, 0.036, "Built-In Digital Equity Safeguards & Clinical Governance", "#9A3412", fontsize=10.0)
    ax.text(
        0.522, b_y + 0.178,
        "• Global recalibration improved accuracy for older (≥65 yr), less-educated, &\n"
        "  isolated adults, yet mildly underestimated US 50–64 yr (+0.451) & English men (+0.409).\n"
        "• Safeguard 1 (Clinical Override): Always pair digital scores with red-flag checks\n"
        "  (progressive neurological deficit, acute mobility collapse, or severe distress).\n"
        "• Safeguard 2 (Built-In 15% Calculator Alert): Cuts FNR 76.5% → 60.1% in US\n"
        "  50–64 yr (FPR 8.9%) & 68.8% → 53.0% in English men (FPR 16.8%).\n"
        "• Safeguard 3 (Governance): Re-audit & recalibrate by age/sex with local EHR data.",
        fontsize=8.6, color=TEXT_DARK, va="top", linespacing=1.38,
    )
    _draw_arrow(ax, 0.251, 0.283, 0.251, 0.256, color="#64748B", lw=2.0)
    _draw_arrow(ax, 0.749, 0.283, 0.749, 0.256, color="#9A3412", lw=2.0)

    out_base = FIG_DIR / "Fig6_DH_Digital_Primary_Care_Workflow"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"[Fig6_DH] Saved {out_base.name}.png & .pdf")
    return out_base.with_suffix(".png")


def package_dh_300ppi_figures() -> None:
    target_dpi = 300
    target_w_px = int(round(19.0 / 2.54 * target_dpi))  # 2244 px = 19.00 cm @ 300 PPI
    mapping = [
        ("Fig1_Cohort_Cascade_and_Outcome_Incidence.png", "Figure_1"),
        ("Fig3_CrossNational_Calibration_Recalibration.png", "Figure_2"),
        ("Fig4_Decision_Curve_Analysis_DCA.png", "Figure_3"),
        ("Fig7_Bidirectional_3x3_Matrix_and_Screening_Yield.png", "Figure_4"),
        ("Fig5_DH_SDoH_Algorithmic_Fairness_Audit.png", "Figure_5"),
        ("Fig6_DH_Digital_Primary_Care_Workflow.png", "Figure_6"),
        ("Fig2_ROC_and_PR_3Cohorts.png", "Supplementary_Figure_S1"),
        ("Fig5_CrossNational_SHAP_Interpretability.png", "Supplementary_Figure_S2"),
    ]
    print(f"\nPackaging Digital Health 300-PPI figures -> {DH_DIR}")
    for src_name, dst_stem in mapping:
        src = FIG_DIR / src_name
        with Image.open(src) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            ow, oh = rgb.size
            nh = int(round(oh * (target_w_px / ow)))
            resized = rgb.resize((target_w_px, nh), Image.Resampling.LANCZOS)
            jpg_out = DH_DIR / f"{dst_stem}.jpg"
            png_out = DH_DIR / f"{dst_stem}.png"
            resized.save(jpg_out, format="JPEG", quality=95, subsampling=0, optimize=True, dpi=(target_dpi, target_dpi))
            resized.save(png_out, format="PNG", dpi=(target_dpi, target_dpi))
            print(f"  {dst_stem}.jpg ({target_w_px}x{nh}, 300 PPI, 19.00 cm, {jpg_out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    plot_fig5_fairness_audit()
    plot_fig6_digital_workflow()
    package_dh_300ppi_figures()
