#!/usr/bin/env python3
"""
Manuscript-Ready Baseline Comparison Figures vs. Swin-Tiny (EXCLUDING ConvNeXt-Tiny,
which is reserved for the follow-up multi-center study).

Models included (21 rows total: 5 backbones x [OCTh, OCTv, OCTA, Meta-LR] + E2E Swin):
  - Swin-Tiny (3-Seed Ens)   [Locked Primary]
  - Swin-Tiny (Seed42)       [1-Seed Parity Reference]
  - RETFound-OCT (Seed42)    [303M ViT-L Ophthalmic Foundation Model]
  - VGG16 (Seed42)           [Classic CNN Baseline]
  - EfficientNet-B0 (Seed42) [Lightweight CNN Baseline]
  - E2E Swin-Tiny CrossAttn+Concat (Seed42) [Mid-Level Joint Fusion Ablation]

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/baseline_comparison_paired/figures_manuscript_no_convnext/
  1. FigM1_Baselines_SingleMod_vs_MetaLR_OOF_Test.{png,pdf}
  2. FigM2_Baselines_Sens_Spec_Percent_Fraction.{png,pdf}
  3. FigM3_All21_Models_OOF_and_Test_Matrix.{png,pdf}
  4. FigM4_Baselines_ROC_PR_and_Efficiency.{png,pdf}
"""

import os
import re
import shutil
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
BASE_DIR = os.path.join(ROOT, "outputs", "baseline_comparison_paired")
FIG_DIR = os.path.join(BASE_DIR, "figures_manuscript_no_convnext")
PACK_FIG_DIR = os.path.join(ROOT, "outputs", "manuscript_revision_pack", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PACK_FIG_DIR, exist_ok=True)

DPI = 300


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, stem: str):
    p_png = os.path.join(FIG_DIR, f"{stem}.png")
    p_pdf = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(p_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(p_pdf, bbox_inches="tight")
    shutil.copy2(p_png, os.path.join(PACK_FIG_DIR, f"{stem}.png"))
    shutil.copy2(p_pdf, os.path.join(PACK_FIG_DIR, f"{stem}.pdf"))
    plt.close(fig)


def parse_ci(s: str):
    m = re.match(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]", str(s).strip())
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    v = float(str(s).split()[0])
    return v, v, v


def parse_cm(s: str):
    tp, fp, fn, tn = [int(x) for x in str(s).split("/")]
    return tp, fp, fn, tn


def main():
    set_style()
    df_oof = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_oof_summary.csv")).set_index("Model")
    df_test = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_test_summary.csv")).set_index("Model")
    oof_preds = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_oof_predictions.csv"))
    test_preds = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_test_predictions.csv"))

    backbones = [
        ("Swin-Tiny (3-Seed Ens)",   "Swin-Tiny\n(3-Seed Primary)"),
        ("Swin-Tiny (Seed42)",       "Swin-Tiny\n(Seed42)"),
        ("RETFound-OCT (Seed42)",    "RETFound-OCT\n(303M, S42)"),
        ("VGG16 (Seed42)",           "VGG16\n(134M, S42)"),
        ("EfficientNet-B0 (Seed42)", "EfficientNet-B0\n(4M, S42)"),
    ]
    e2e_key = "E2E Swin-Tiny CrossAttn+Concat (Seed42)"

    # =========================================================================
    # FIG M1: 2x2 Grouped Bar Chart — Single Modalities vs Meta-LR + E2E
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    mod_specs = [
        ("OCTh",    "#4C78A8"),
        ("OCTv",    "#54A24B"),
        ("OCTA",    "#F58518"),
        ("Meta-LR", "#E45756"),
    ]
    x_base = np.arange(len(backbones))
    width = 0.19

    panels = [
        (axes[0, 0], df_oof,  "AUROC", "(a) 77-Patient Paired OOF CV (N=873) -- AUROC", (0.65, 1.03)),
        (axes[0, 1], df_oof,  "AUPRC", "(b) 77-Patient Paired OOF CV (N=873) -- AUPRC", (0.20, 0.98)),
        (axes[1, 0], df_test, "AUROC", "(c) 11-Patient Held-Out Test (N=119) -- AUROC", (0.50, 1.05)),
        (axes[1, 1], df_test, "AUPRC", "(d) 11-Patient Held-Out Test (N=119) -- AUPRC", (0.15, 1.05)),
    ]

    for ax, df_src, col, title, ylim in panels:
        for j, (mod_lbl, col_hex) in enumerate(mod_specs):
            vals, lo_e, hi_e = [], [], []
            for bkey, _ in backbones:
                v, lo, hi = parse_ci(df_src.loc[f"{bkey} | {mod_lbl}", col])
                vals.append(v)
                lo_e.append(max(0.0, v - lo))
                hi_e.append(max(0.0, hi - v))
            offs = x_base + (j - 1.5) * width
            ax.bar(offs, vals, width=width, color=col_hex, edgecolor="#222222", linewidth=0.6,
                   yerr=[lo_e, hi_e], capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#333333"},
                   label=mod_lbl, alpha=0.92)
            for xi, v in zip(offs, vals):
                ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0,
                        fontweight="bold" if mod_lbl == "Meta-LR" else "normal", rotation=90,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))

        ve, loe, hie = parse_ci(df_src.loc[e2e_key, col])
        xe = len(backbones) - 0.12
        ax.bar([xe], [ve], width=0.38, color="#8C564B", edgecolor="#222222", linewidth=0.8,
               yerr=[[max(0, ve - loe)], [max(0, hie - ve)]], capsize=3.0,
               error_kw={"lw": 1.0, "ecolor": "#333333"}, label="E2E Swin CrossAttn+Concat", alpha=0.92)
        ax.text(xe, ve + 0.006, f"{ve:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", rotation=90,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))

        v_ref, _, _ = parse_ci(df_src.loc["Swin-Tiny (3-Seed Ens) | Meta-LR", col])
        ax.axhline(v_ref, color="#E45756", ls="--", lw=1.0, alpha=0.65)

        ax.set_xticks(list(x_base) + [xe])
        ax.set_xticklabels([b[1] for b in backbones] + ["E2E Swin\nCrossAttn"], fontsize=8.8, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_ylabel(col, fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)
        if ax is axes[0, 0]:
            ax.legend(loc="lower left", ncol=5, frameon=True, fontsize=8.0)

    fig.suptitle(
        "Single-Modality vs. Calibrated Meta-LR Stacking & End-to-End Fusion vs. Swin-Tiny\n"
        "(Identical Paired Split; Error Bars = B=5,000 Patient-Cluster 95% CIs; Red Dashed = Swin-Tiny 3-Seed Meta-LR)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, "FigM1_Baselines_SingleMod_vs_MetaLR_OOF_Test")

    # =========================================================================
    # FIG M2: Fusion Models Sensitivity & Specificity (% + Exact Fraction)
    # =========================================================================
    fusion_order = [
        ("Swin-Tiny (3-Seed Ens) | Meta-LR",        "Swin-Tiny (3-Seed) | Meta-LR"),
        ("Swin-Tiny (Seed42) | Meta-LR",            "Swin-Tiny (S42) | Meta-LR"),
        ("RETFound-OCT (Seed42) | Meta-LR",         "RETFound-OCT (303M) | Meta-LR"),
        ("E2E Swin-Tiny CrossAttn+Concat (Seed42)", "E2E Swin CrossAttn+Concat (S42)"),
        ("VGG16 (Seed42) | Meta-LR",                "VGG16 (134M) | Meta-LR"),
        ("EfficientNet-B0 (Seed42) | Meta-LR",      "EfficientNet-B0 (4M) | Meta-LR"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), sharey=True)
    y_pos = np.arange(len(fusion_order))[::-1]
    bar_h = 0.36

    for ax, df_src, n_pos, n_neg, title in [
        (axes[0], df_oof,  113, 760, "(a) 77-Patient Paired OOF CV (113 Active / 760 Inactive)"),
        (axes[1], df_test, 21,  98,  "(b) 11-Patient Held-Out Test (21 Active / 98 Inactive)"),
    ]:
        sens_v, spec_v, sens_lbl, spec_lbl = [], [], [], []
        for k, _ in fusion_order:
            r = df_src.loc[k]
            tp, fp, fn, tn = parse_cm(r["TP_FP_FN_TN"])
            se = 100.0 * float(r["Sens"])
            sp = 100.0 * float(r["Spec"])
            sens_v.append(se)
            spec_v.append(sp)
            sens_lbl.append(f"{se:.1f}% ({tp}/{n_pos})")
            spec_lbl.append(f"{sp:.1f}% ({tn}/{n_neg})")

        ax.barh(y_pos + bar_h / 2, sens_v, height=bar_h, color="#D62728", alpha=0.88, edgecolor="#222222", lw=0.6, label="Sensitivity (Recall)")
        ax.barh(y_pos - bar_h / 2, spec_v, height=bar_h, color="#1F77B4", alpha=0.88, edgecolor="#222222", lw=0.6, label="Specificity")

        for yp, se, sl, sp, spl in zip(y_pos, sens_v, sens_lbl, spec_v, spec_lbl):
            ax.text(se + 1.2, yp + bar_h / 2, sl, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#8B0000")
            ax.text(sp + 1.2, yp - bar_h / 2, spl, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F3D6E")

        ax.set_xlim(0, 126)
        ax.set_xlabel("Percentage (%)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="x", alpha=0.25)
        ax.axvline(80, color="#666666", ls=":", lw=1.0, alpha=0.6)
        ax.axvline(90, color="#666666", ls="--", lw=1.0, alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True, fontsize=9.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([x[1] for x in fusion_order], fontsize=9.5, fontweight="bold")
    fig.suptitle(
        "Sensitivity & Specificity Comparison (Percentage & Exact Fraction) -- Swin-Tiny vs. Baselines\n"
        "All Operating Thresholds Locked Strictly on 77-Patient OOF CV (Youden-J)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    save_fig(fig, "FigM2_Baselines_Sens_Spec_Percent_Fraction")

    # =========================================================================
    # FIG M3: Complete 21-Model Annotated Matrix (OOF & Test, % + Fraction)
    # =========================================================================
    ordered_21 = []
    for bkey, _ in backbones:
        for m in ["OCTh", "OCTv", "OCTA", "Meta-LR"]:
            ordered_21.append(f"{bkey} | {m}")
    ordered_21.append(e2e_key)

    short_labels = [
        k.replace("Swin-Tiny (3-Seed Ens)", "Swin-T (3S)")
         .replace("Swin-Tiny (Seed42)", "Swin-T (S42)")
         .replace("RETFound-OCT (Seed42)", "RETFound (S42)")
         .replace("VGG16 (Seed42)", "VGG16 (S42)")
         .replace("EfficientNet-B0 (Seed42)", "EffNet-B0 (S42)")
         .replace("E2E Swin-Tiny CrossAttn+Concat (Seed42)", "E2E Swin CrossAttn (S42)")
        for k in ordered_21
    ]

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 9.8), sharey=True)
    col_names = ["AUROC", "AUPRC", "BalAcc", "Sens (% / frac)", "Spec (% / frac)", "F1", "BCE"]

    for ax, df_src, n_pos, n_neg, title in [
        (axes[0], df_oof,  113, 760, "(a) 77-Patient Paired OOF CV (N = 873: 113 Active / 760 Inactive)"),
        (axes[1], df_test, 21,  98,  "(b) 11-Patient Held-Out Test (N = 119: 21 Active / 98 Inactive)"),
    ]:
        mat_norm = np.zeros((len(ordered_21), len(col_names)))
        texts = []
        raw_cols = {c: [] for c in range(len(col_names))}

        for i, k in enumerate(ordered_21):
            r = df_src.loc[k]
            auc_v, _, _ = parse_ci(r["AUROC"])
            pr_v, _, _ = parse_ci(r["AUPRC"])
            ba_v = float(r["BalAcc"])
            se_v = float(r["Sens"])
            sp_v = float(r["Spec"])
            f1_v = float(r["F1"])
            bce_v = float(r["BCE"])
            tp, fp, fn, tn = parse_cm(r["TP_FP_FN_TN"])

            vals = [auc_v, pr_v, ba_v, se_v, sp_v, f1_v, -bce_v]
            for j, v in enumerate(vals):
                raw_cols[j].append(v)
            texts.append([
                f"{auc_v:.3f}",
                f"{pr_v:.3f}",
                f"{100*ba_v:.1f}%",
                f"{100*se_v:.1f}% ({tp}/{n_pos})",
                f"{100*sp_v:.1f}% ({tn}/{n_neg})",
                f"{f1_v:.3f}",
                f"{bce_v:.3f}",
            ])

        for j in range(len(col_names)):
            arr = np.array(raw_cols[j])
            lo, hi = np.percentile(arr, 5), np.percentile(arr, 98)
            mat_norm[:, j] = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

        ax.imshow(mat_norm, cmap="RdYlGn", aspect="auto", vmin=-0.12, vmax=1.15)
        for i in range(len(ordered_21)):
            is_meta = ("Meta-LR" in ordered_21[i]) or ("E2E" in ordered_21[i])
            for j in range(len(col_names)):
                ax.text(j, i, texts[i][j], ha="center", va="center",
                        fontsize=8.0 if j in (3, 4) else 8.4,
                        fontweight="bold" if is_meta else "normal",
                        color="#111111")
            if (i + 1) % 4 == 0 and i < len(ordered_21) - 1:
                ax.axhline(i + 0.5, color="#0F2544", lw=1.6)

        ax.set_xticks(np.arange(len(col_names)))
        ax.set_xticklabels(col_names, fontsize=9.0, fontweight="bold")
        ax.xaxis.tick_top()
        ax.set_title(title, fontweight="bold", pad=26)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#444444")

    axes[0].set_yticks(np.arange(len(ordered_21)))
    axes[0].set_yticklabels(short_labels, fontsize=9.0, fontweight="bold")
    fig.suptitle(
        "Complete 21-Model Controlled Paired Benchmark Matrix (Single Modalities + Meta-LR + E2E Fusion)\n"
        "Bold Rows = Multimodal Fusion Models | Green = Stronger Performance | Thresholds Locked on OOF Youden",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save_fig(fig, "FigM3_All21_Models_OOF_and_Test_Matrix")

    # =========================================================================
    # FIG M4: 2x2 ROC/PR Curves + OOF AUROC vs. Model Size (Parameter Efficiency)
    # =========================================================================
    fus_styles = [
        ("Swin-Tiny (3-Seed Ens) | Meta-LR",        "Swin-Tiny (3-Seed) Meta-LR",    "#D62728", "-",  2.6, 82.5),
        ("Swin-Tiny (Seed42) | Meta-LR",            "Swin-Tiny (S42) Meta-LR",       "#FF7F0E", "--", 2.0, 82.5),
        ("RETFound-OCT (Seed42) | Meta-LR",         "RETFound-OCT (303M) Meta-LR",   "#9467BD", "-",  2.1, 910.0),
        ("E2E Swin-Tiny CrossAttn+Concat (Seed42)", "E2E Swin CrossAttn+Concat",     "#8C564B", "-.", 2.0, 87.9),
        ("VGG16 (Seed42) | Meta-LR",                "VGG16 (134M) Meta-LR",          "#1F77B4", ":",  1.8, 402.8),
        ("EfficientNet-B0 (Seed42) | Meta-LR",      "EfficientNet-B0 (4M) Meta-LR",  "#17BECF", ":",  1.8, 12.0),
    ]

    y_oof = oof_preds["y_true"].to_numpy(dtype=int)
    y_test = test_preds["y_true"].to_numpy(dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2))

    for k, lbl, col, ls, lw, params_m in fus_styles:
        po = oof_preds[k].to_numpy(dtype=float)
        pt = test_preds[k].to_numpy(dtype=float)
        auco, lo_o, hi_o = parse_ci(df_oof.loc[k, "AUROC"])
        auct, _, _ = parse_ci(df_test.loc[k, "AUROC"])
        prt, _, _ = parse_ci(df_test.loc[k, "AUPRC"])

        fpr_o, tpr_o, _ = roc_curve(y_oof, po)
        fpr_t, tpr_t, _ = roc_curve(y_test, pt)
        pre_t, rec_t, _ = precision_recall_curve(y_test, pt)

        axes[0, 0].plot(fpr_o, tpr_o, color=col, ls=ls, lw=lw, label=f"{lbl} ({auco:.3f})")
        axes[0, 1].plot(fpr_t, tpr_t, color=col, ls=ls, lw=lw, label=f"{lbl} ({auct:.3f})")
        axes[1, 0].plot(rec_t, pre_t, color=col, ls=ls, lw=lw, label=f"{lbl} ({prt:.3f})")

        # Panel (d): Parameter Efficiency (Log Total Params vs OOF AUROC with 95% CI vertical bars)
        mk = "*" if "3-Seed" in k else "o"
        ms = 240 if "3-Seed" in k else 120
        axes[1, 1].errorbar([params_m], [auco], yerr=[[auco - lo_o], [hi_o - auco]],
                            fmt="none", ecolor=col, elinewidth=1.4, capsize=4, alpha=0.75, zorder=5)
        axes[1, 1].scatter([params_m], [auco], s=ms, color=col, marker=mk, edgecolor="#111111", lw=1.1, zorder=9)

    ann_eff = {
        "Swin-Tiny (3-Seed Ens) | Meta-LR":        (82.5,  0.9583, (140.0, 0.971), "center"),
        "Swin-Tiny (Seed42) | Meta-LR":            (82.5,  0.9467, (36.0,  0.950), "right"),
        "RETFound-OCT (Seed42) | Meta-LR":         (910.0, 0.9475, (620.0, 0.962), "center"),
        "E2E Swin-Tiny CrossAttn+Concat (Seed42)": (87.9,  0.9332, (42.0,  0.915), "center"),
        "VGG16 (Seed42) | Meta-LR":                (402.8, 0.9368, (265.0, 0.922), "center"),
        "EfficientNet-B0 (Seed42) | Meta-LR":      (12.0,  0.9333, (22.0,  0.936), "left"),
    }
    for k, lbl, col, ls, lw, params_m in fus_styles:
        px, py, (tx, ty), ha = ann_eff[k]
        auct, _, _ = parse_ci(df_test.loc[k, "AUROC"])
        short = lbl.replace(" Meta-LR", "").replace(" (S42)", "")
        txt = f"{short}\nOOF {py:.3f} | Test {auct:.3f}"
        axes[1, 1].annotate(txt, xy=(px, py), xytext=(tx, ty),
                            fontsize=8.1, fontweight="bold", color=col, ha=ha, va="center",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
                            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))

    axes[0, 0].plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    axes[0, 0].set_title("(a) ROC Curves -- 77-Patient Paired OOF CV (N=873)", fontweight="bold")
    axes[0, 0].set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    axes[0, 0].set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8.2)

    axes[0, 1].plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    axes[0, 1].set_title("(b) ROC Curves -- 11-Patient Held-Out Test (N=119)", fontweight="bold")
    axes[0, 1].set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    axes[0, 1].set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(loc="lower right", frameon=True, fontsize=8.2)

    axes[1, 0].axhline(y_test.mean(), color="#555555", ls=":", lw=1.0, label=f"Prevalence ({y_test.mean():.3f})")
    axes[1, 0].set_title("(c) PR Curves -- 11-Patient Held-Out Test (N=119)", fontweight="bold")
    axes[1, 0].set_xlabel("Recall (Sensitivity)", fontweight="bold")
    axes[1, 0].set_ylabel("Precision (PPV)", fontweight="bold")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(loc="lower left", frameon=True, fontsize=8.2)

    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlim(7, 1600)
    axes[1, 1].set_ylim(0.892, 0.986)
    axes[1, 1].set_xticks([10, 30, 82.5, 200, 400, 910])
    axes[1, 1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1, 1].set_xticklabels(["10M", "30M", "82.5M\n(Swin)", "200M", "403M\n(VGG16)", "910M\n(RETFound)"])
    axes[1, 1].set_xlabel("Total 3-Branch Parameter Count (Log Scale)", fontweight="bold")
    axes[1, 1].set_ylabel("77-Patient OOF CV AUROC [95% Cluster CI]", fontweight="bold")
    axes[1, 1].set_title("(d) Accuracy vs. Model Scale (Swin-Tiny 11x Smaller Than RETFound)", fontweight="bold")
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(
        "Head-to-Head Multimodal Benchmark: Swin-Tiny Stacking vs. CNN, Foundation-Model & E2E Baselines",
        fontsize=13.0, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    save_fig(fig, "FigM4_Baselines_ROC_PR_and_Efficiency")

    print(f"DONE! Saved 4 manuscript-ready figures (no ConvNeXt) to:\n  {FIG_DIR}\n  {PACK_FIG_DIR}")


if __name__ == "__main__":
    main()
