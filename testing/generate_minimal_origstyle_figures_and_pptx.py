#!/usr/bin/env python3
"""
Generate Minimal-Word Manuscript Figures Matching Original IEEE JBHI Style
(mCNV_JBHI_Final_04.pdf) + Editable-Layout PowerPoint Deck.

Visual Identity (sampled directly from mCNV_JBHI_Final_04.pdf):
  - Typography   : Liberation Serif (Times New Roman metrics) in plots;
                   Times New Roman in editable PowerPoint text boxes.
  - Learning     : Training #333333, Validation #E64848 (with subtle +/-SD band).
  - Confusion    : Blue ramp #EAF0FB -> #9BB6E6 -> #1C40AC with per-panel colorbars.
  - Architectures:
      * Swin-Tiny (Primary 3-Seed) : bar #ECDC8C / line #D6B83E  (exact original gold)
      * EfficientNet-B0            : #D4605C                     (exact original coral)
      * VGG16                      : #84B0D4                     (exact original steel blue)
      * RETFound-OCT               : #76B08E                     (harmonious sage green)
      * E2E Swin CrossAttn         : #9D84B7                     (harmonious muted lavender)
      * Swin-Tiny (Seed42)         : #B89830                     (dashed parity reference)
  - Minimal words: Zero suptitles, zero verbose callout boxes, concise axis labels.
  - ConvNeXt-Tiny is intentionally excluded (reserved for follow-up multi-center study).

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/manuscript_revision_pack/
  figures_minimal_origstyle/
    panels/      (individual high-DPI sub-panels for drag-and-drop editing)
    composites/  (ready-to-submit 300 DPI PNG + vector PDF composite figures)
  Manuscript_Figures_Editable_Layout.pptx
"""

import os
import re
import json
import joblib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sklearn.metrics import roc_curve, precision_recall_curve

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
OOF_DIR = os.path.join(ROOT, "outputs", "meta_stacking_stage3", "ens_3seed")
TEST_DIR = os.path.join(ROOT, "outputs", "final_test_evaluation_stage3", "ens_3seed")
BASE_DIR = os.path.join(ROOT, "outputs", "baseline_comparison_paired")
TRAIN_DIR = os.path.join(ROOT, "outputs", "training", "swin_tiny")
MANIFEST_PATH = os.path.join(ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv")
SCORECAM_IND = os.path.join(TEST_DIR, "scorecam", "paired_individual_images")

PACK_ROOT = os.path.join(ROOT, "outputs", "manuscript_revision_pack")
STYLE_ROOT = os.path.join(PACK_ROOT, "figures_minimal_origstyle")
PANEL_DIR = os.path.join(STYLE_ROOT, "panels")
COMP_DIR = os.path.join(STYLE_ROOT, "composites")
PPTX_PATH = os.path.join(PACK_ROOT, "Manuscript_Figures_Editable_Layout.pptx")

os.makedirs(PANEL_DIR, exist_ok=True)
os.makedirs(COMP_DIR, exist_ok=True)

DPI = 300

# ---------------------------------------------------------------------------
# EXACT ORIGINAL MANUSCRIPT PALETTE & STYLE
# ---------------------------------------------------------------------------
C_TRAIN = "#333333"
C_VAL = "#E64848"

C_SWIN_LINE = "#D6B83E"
C_SWIN_BAR = "#ECDC8C"
C_SWIN42 = "#B39328"
C_EFFNET = "#D4605C"
C_VGG = "#84B0D4"
C_RETFOUND = "#76B08E"
C_E2E = "#9D84B7"

C_CM_LIGHT = "#EAF0FB"
C_CM_MID = "#9BB6E6"
C_CM_DARK = "#1C40AC"
ORIG_BLUES = LinearSegmentedColormap.from_list(
    "orig_jbhi_blues", ["#F2F6FC", "#C8D8F4", "#7C9EDB", "#1C40AC"]
)

LOCKED_SEED42_RUNS = {
    "OCTh": ("OCT0", "NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3_1221_201131_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100"),
    "OCTv": ("OCT1", "NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4_1221_211933_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100"),
    "OCTA": ("OCTA3", "OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5_1222_202754_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_EP100"),
}

MOD_TEX = {
    "OCTh": r"OCT$_{\mathrm{h}}$",
    "OCTv": r"OCT$_{\mathrm{v}}$",
    "OCTA": "OCTA",
    "Meta-LR": "Meta-learner",
}


def set_orig_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
    })


def save_panel(fig, name: str) -> str:
    path = os.path.join(PANEL_DIR, f"{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    return path


def save_composite(fig, stem: str):
    fig.savefig(os.path.join(COMP_DIR, f"{stem}.png"), dpi=DPI, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig.savefig(os.path.join(COMP_DIR, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def style_box_axes(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#333333")
        s.set_linewidth(0.8)


def style_l_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def parse_ci(s: str):
    m = re.match(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]", str(s).strip())
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    v = float(str(s).split()[0])
    return v, v, v


def parse_cm(s: str):
    return tuple(int(x) for x in str(s).split("/"))


def compute_ece_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    xs, ys = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        nb = int(m.sum())
        if nb > 0:
            acc = float(y[m].mean())
            conf = float(p[m].mean())
            ece += (nb / n) * abs(acc - conf)
            xs.append(conf)
            ys.append(acc)
    return float(ece), np.array(xs), np.array(ys)


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    n = len(y)
    yp = (p >= pt).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1.0 - pt))


def make_legend_strip(handles, labels, ncol, path_name, fontsize=10.0, frameon=True):
    fig = plt.figure(figsize=(max(2.6, ncol * 1.65), 0.42))
    leg = fig.legend(
        handles, labels, loc="center", ncol=ncol,
        frameon=frameon, fontsize=fontsize,
        handlelength=1.8, columnspacing=1.2, handletextpad=0.5,
        edgecolor="#666666", fancybox=False, framealpha=1.0,
    )
    if frameon:
        leg.get_frame().set_linewidth(0.75)
    return save_panel(fig, path_name)


# ===========================================================================
# PART 1: GENERATE ALL MODULAR PANELS + COMPOSITE FIGURES
# ===========================================================================
def generate_all_figures():
    set_orig_style()
    panels = {}

    # Load all datasets
    man = pd.read_csv(MANIFEST_PATH)
    oof_s3 = pd.read_csv(os.path.join(OOF_DIR, "all_models_oof_predictions.csv"))
    test_s3 = pd.read_csv(os.path.join(TEST_DIR, "heldout_test_predictions.csv"))
    oof_b = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_oof_predictions.csv"))
    test_b = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_test_predictions.csv"))
    df_oof_sum = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_oof_summary.csv")).set_index("Model")
    df_test_sum = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_test_summary.csv")).set_index("Model")
    df_meta_w = pd.read_csv(os.path.join(BASE_DIR, "all_baselines_meta_weights.csv")).set_index("Backbone")
    pipe_swin = joblib.load(os.path.join(OOF_DIR, "MetaLR_3Mod_Calib_model.pkl"))
    w_swin = pipe_swin.named_steps["lr"].coef_[0]
    with open(os.path.join(OOF_DIR, "stacking_provenance.json")) as f:
        stack_prov = json.load(f)
    test_thr_df = pd.read_csv(os.path.join(TEST_DIR, "test_threshold_metrics_oof_locked.csv"))

    y_oof = oof_s3["y_true"].to_numpy(dtype=int)
    y_test = test_s3["y_true"].to_numpy(dtype=int)

    # OOF-locked Youden thresholds for Swin-Tiny 3-Seed
    oof_youden_thr = {}
    for m in ["OCT0", "OCT1", "OCTA3", "MetaLR_3Mod_Calib"]:
        p = oof_s3[f"prob_{m}"].to_numpy(dtype=float)
        fpr, tpr, thrs = roc_curve(y_oof, p)
        oof_youden_thr[m] = float(thrs[int(np.argmax(tpr - fpr))])
    thr_boot95 = float(
        test_thr_df[(test_thr_df["model"] == "MetaLR_3Mod_Calib") & (test_thr_df["threshold_rule"] == "oof_boot95_sens92")]["threshold"].iloc[0]
    )

    # -----------------------------------------------------------------------
    # FIG 7: LEARNING CURVES (exact original 2x3 style)
    # -----------------------------------------------------------------------
    print("[1/10] Fig 7 — Learning Curves...")
    lc_data = {}
    for disp_mod, (dir_mod, run_tag) in LOCKED_SEED42_RUNS.items():
        fold_dfs = [
            pd.read_csv(os.path.join(TRAIN_DIR, dir_mod, run_tag, "Kfold", f"fold{f}", "metrics.csv"))
            for f in range(1, 6)
        ]
        max_ep = min(35, max(len(d) for d in fold_dfs))
        ep = np.arange(1, max_ep + 1)

        def _agg(col):
            ms, ss = [], []
            for e in ep:
                vals = [d.loc[d["epoch"] == e, col].values[0] for d in fold_dfs if (d["epoch"] == e).any()]
                ms.append(np.mean(vals) if vals else np.nan)
                ss.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            return np.array(ms), np.array(ss)

        lc_data[disp_mod] = {
            "ep": ep,
            "tr_acc": _agg("train_acc"),
            "va_acc": _agg("val_acc"),
            "tr_bce": _agg("train_bce"),
            "va_bce": _agg("val_bce"),
        }

    def _draw_lc(ax, ep, tr_ms, va_ms, ylabel, ylim=(0.0, 1.0)):
        ax.plot(ep, tr_ms[0], color=C_TRAIN, lw=1.25, label="Training")
        ax.fill_between(ep, np.clip(tr_ms[0] - tr_ms[1], 0, 1), np.clip(tr_ms[0] + tr_ms[1], 0, 1),
                        color=C_TRAIN, alpha=0.11, lw=0)
        ax.plot(ep, va_ms[0], color=C_VAL, lw=1.25, label="Validation")
        ax.fill_between(ep, np.clip(va_ms[0] - va_ms[1], 0, 1), np.clip(va_ms[0] + va_ms[1], 0, 1),
                        color=C_VAL, alpha=0.13, lw=0)
        ax.set_xlim(0, max(30, int(ep[-1])))
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        style_box_axes(ax)

    # Individual panels for PPTX
    for idx, mod in enumerate(["OCTh", "OCTv", "OCTA"]):
        d = lc_data[mod]
        fig, ax = plt.subplots(figsize=(3.55, 2.35))
        _draw_lc(ax, d["ep"], d["tr_acc"], d["va_acc"], "Accuracy")
        panels[f"fig7_acc_{mod}"] = save_panel(fig, f"fig7_acc_{mod}")

        fig, ax = plt.subplots(figsize=(3.55, 2.35))
        _draw_lc(ax, d["ep"], d["tr_bce"], d["va_bce"], "Loss")
        panels[f"fig7_loss_{mod}"] = save_panel(fig, f"fig7_loss_{mod}")

    panels["fig7_legend"] = make_legend_strip(
        [Line2D([0], [0], color=C_TRAIN, lw=1.4), Line2D([0], [0], color=C_VAL, lw=1.4)],
        ["Training", "Validation"], ncol=2, path_name="fig7_legend", fontsize=10.5
    )

    # Composite Fig 7
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.8))
    for j, mod in enumerate(["OCTh", "OCTv", "OCTA"]):
        d = lc_data[mod]
        _draw_lc(axes[0, j], d["ep"], d["tr_acc"], d["va_acc"], "Accuracy")
        axes[0, j].set_title(MOD_TEX[mod], pad=6)
        axes[0, j].text(0.5, -0.32, f"({chr(97 + j)})", transform=axes[0, j].transAxes, ha="center", va="top", fontsize=10.5)
        _draw_lc(axes[1, j], d["ep"], d["tr_bce"], d["va_bce"], "Loss")
        axes[1, j].text(0.5, -0.32, f"({chr(100 + j)})", transform=axes[1, j].transAxes, ha="center", va="top", fontsize=10.5)
    fig.legend(
        [Line2D([0], [0], color=C_TRAIN, lw=1.4), Line2D([0], [0], color=C_VAL, lw=1.4)],
        ["Training", "Validation"], loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=2, frameon=True, edgecolor="#666666", fancybox=False
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.6)
    save_composite(fig, "Fig7_Learning_Curves")

    # -----------------------------------------------------------------------
    # FIG 8 (TEST) & FIG 8S (OOF): CONFUSION MATRICES (exact original 1x4 style)
    # -----------------------------------------------------------------------
    print("[2/10] Fig 8 & 8S — Confusion Matrices...")
    cm_models = [
        ("OCT0", "OCTh", r"OCT$_{\mathrm{h}}$"),
        ("OCT1", "OCTv", r"OCT$_{\mathrm{v}}$"),
        ("OCTA3", "OCTA", "OCTA"),
        ("MetaLR_3Mod_Calib", "Meta", "Meta-learner"),
    ]

    def _draw_cm(fig, ax, cm, show_title=None):
        vmax = max(int(cm.max()), 1)
        im = ax.imshow(cm, cmap=ORIG_BLUES, vmin=0, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5, length=2.5)
        cbar.outline.set_linewidth(0.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Inactive", "Active"], fontsize=9.0)
        ax.set_yticklabels(["Inactive", "Active"], rotation=90, va="center", fontsize=9.0)
        ax.set_xlabel("Predicted label", fontsize=9.8, labelpad=4)
        ax.set_ylabel("True label", fontsize=9.8, labelpad=4)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        thresh = vmax * 0.55
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                ax.text(j, i, f"{val}", ha="center", va="center",
                        color="white" if val >= thresh else "#111111",
                        fontsize=12.5, fontweight="bold")
        if show_title is not None:
            ax.set_title(show_title, fontsize=12.0, pad=8)

    for tag, df_src, y_src in [("fig8_test", test_s3, y_test), ("fig8s_oof", oof_s3, y_oof)]:
        cms = []
        for mkey, short_m, disp_t in cm_models:
            p = df_src[f"prob_{mkey}"].to_numpy(dtype=float)
            yp = (p >= oof_youden_thr[mkey]).astype(int)
            tn = int(((yp == 0) & (y_src == 0)).sum())
            fp = int(((yp == 1) & (y_src == 0)).sum())
            fn = int(((yp == 0) & (y_src == 1)).sum())
            tp = int(((yp == 1) & (y_src == 1)).sum())
            cm = np.array([[tn, fp], [fn, tp]])
            cms.append((short_m, disp_t, cm))

            fig, ax = plt.subplots(figsize=(2.95, 2.55))
            _draw_cm(fig, ax, cm, show_title=None)
            panels[f"{tag}_{short_m}"] = save_panel(fig, f"{tag}_{short_m}")

        fig, axes = plt.subplots(1, 4, figsize=(12.2, 2.85))
        for ax, (short_m, disp_t, cm) in zip(axes, cms):
            _draw_cm(fig, ax, cm, show_title=disp_t)
        fig.tight_layout(w_pad=1.6)
        comp_name = "Fig8_Confusion_Matrices_Test" if tag == "fig8_test" else "Fig8S_Confusion_Matrices_OOF"
        save_composite(fig, comp_name)

    # -----------------------------------------------------------------------
    # FIG 9 / 9S (ROC) & FIG 10 / 10S (PR) — Exact Original 2x2 Layout!
    # -----------------------------------------------------------------------
    print("[3/10] Fig 9/9S (ROC) & Fig 10/10S (PR)...")
    arch_specs = [
        ("Swin-Tiny (3-Seed Ens)", "Swin-Tiny",       C_SWIN_LINE, "s", 1.75, "-"),
        ("EfficientNet-B0 (Seed42)", "EfficientNet-B0", C_EFFNET,  "o", 1.45, "-"),
        ("VGG16 (Seed42)",           "VGG16",           C_VGG,     "^", 1.45, "-"),
        ("RETFound-OCT (Seed42)",    "RETFound-OCT",    C_RETFOUND,"D", 1.50, "-"),
    ]
    e2e_col = "E2E Swin-Tiny CrossAttn+Concat (Seed42)"

    def _plot_sparse_markers(ax, x, y, color, marker, lw, ls, label, zorder):
        # Clean line with subtle sparse markers matching original Fig 9/10 aesthetic
        step = max(1, len(x) // 14)
        ax.plot(x, y, color=color, lw=lw, ls=ls, marker=marker, markevery=step,
                markersize=3.2, markeredgewidth=0.4, label=label, zorder=zorder)

    leg_handles_5 = [
        Line2D([0], [0], color=col, lw=1.6, marker=mk, markersize=4.0, label=lbl)
        for _, lbl, col, mk, _, _ in arch_specs
    ] + [Line2D([0], [0], color=C_E2E, lw=1.5, ls="--", marker="v", markersize=4.0, label="E2E Swin")]
    leg_labels_5 = [lbl for _, lbl, _, _, _, _ in arch_specs] + ["E2E Swin"]
    panels["fig9_10_legend"] = make_legend_strip(leg_handles_5, leg_labels_5, ncol=5, path_name="fig9_10_legend", fontsize=9.8)

    for cohort_tag, df_src, y_src in [("test", test_b, y_test), ("oof", oof_b, y_oof)]:
        # ROC (Fig 9 / 9S)
        fig_comp, axes_comp = plt.subplots(2, 2, figsize=(7.6, 6.8))
        for idx, mod in enumerate(["OCTh", "OCTv", "OCTA", "Meta-LR"]):
            ax_c = axes_comp[idx // 2, idx % 2]
            for is_single in (True, False):
                if is_single:
                    fig_s, ax = plt.subplots(figsize=(3.65, 3.15))
                else:
                    ax = ax_c
                ax.plot([0, 1], [0, 1], color="#666666", ls="--", lw=0.85, zorder=1)
                for bkey, lbl, col, mk, lw, ls in arch_specs:
                    p = df_src[f"{bkey} | {mod}"].to_numpy(dtype=float)
                    fpr, tpr, _ = roc_curve(y_src, p)
                    z = 8 if bkey.startswith("Swin-Tiny") else 4
                    _plot_sparse_markers(ax, fpr, tpr, col, mk, lw, ls, lbl, z)
                if mod == "Meta-LR":
                    pe = df_src[e2e_col].to_numpy(dtype=float)
                    fpr_e, tpr_e, _ = roc_curve(y_src, pe)
                    _plot_sparse_markers(ax, fpr_e, tpr_e, C_E2E, "v", 1.45, "--", "E2E Swin", 5)
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 1.03)
                ax.set_xticks(np.arange(0.0, 1.01, 0.2))
                ax.set_yticks(np.arange(0.0, 1.01, 0.2))
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                style_box_axes(ax)
                if is_single:
                    panels[f"fig9_{cohort_tag}_{mod}"] = save_panel(fig_s, f"fig9_{cohort_tag}_{mod}")
                else:
                    ax.text(0.5, -0.24, f"({chr(97 + idx)})", transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

        fig_comp.legend(
            leg_handles_5, leg_labels_5, loc="upper center", bbox_to_anchor=(0.5, 1.015),
            ncol=5, frameon=True, edgecolor="#666666", fancybox=False, fontsize=8.8,
            handlelength=1.6, columnspacing=0.9, handletextpad=0.4
        )
        fig_comp.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.6)
        save_composite(fig_comp, "Fig9_ROC_Curves_Test" if cohort_tag == "test" else "Fig9S_ROC_Curves_OOF")

        # PR (Fig 10 / 10S)
        fig_comp, axes_comp = plt.subplots(2, 2, figsize=(7.6, 6.8))
        prev = float(y_src.mean())
        for idx, mod in enumerate(["OCTh", "OCTv", "OCTA", "Meta-LR"]):
            ax_c = axes_comp[idx // 2, idx % 2]
            for is_single in (True, False):
                if is_single:
                    fig_s, ax = plt.subplots(figsize=(3.65, 3.15))
                else:
                    ax = ax_c
                ax.axhline(prev, color="#888888", ls=":", lw=0.85, zorder=1)
                for bkey, lbl, col, mk, lw, ls in arch_specs:
                    p = df_src[f"{bkey} | {mod}"].to_numpy(dtype=float)
                    prec, rec, _ = precision_recall_curve(y_src, p)
                    z = 8 if bkey.startswith("Swin-Tiny") else 4
                    _plot_sparse_markers(ax, rec, prec, col, mk, lw, ls, lbl, z)
                if mod == "Meta-LR":
                    pe = df_src[e2e_col].to_numpy(dtype=float)
                    prec_e, rec_e, _ = precision_recall_curve(y_src, pe)
                    _plot_sparse_markers(ax, rec_e, prec_e, C_E2E, "v", 1.45, "--", "E2E Swin", 5)
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 1.04)
                ax.set_xticks(np.arange(0.0, 1.01, 0.2))
                ax.set_yticks(np.arange(0.0, 1.01, 0.2))
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                style_box_axes(ax)
                if is_single:
                    panels[f"fig10_{cohort_tag}_{mod}"] = save_panel(fig_s, f"fig10_{cohort_tag}_{mod}")
                else:
                    ax.text(0.5, -0.24, f"({chr(97 + idx)})", transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

        fig_comp.legend(
            leg_handles_5, leg_labels_5, loc="upper center", bbox_to_anchor=(0.5, 1.015),
            ncol=5, frameon=True, edgecolor="#666666", fancybox=False, fontsize=8.8,
            handlelength=1.6, columnspacing=0.9, handletextpad=0.4
        )
        fig_comp.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.6)
        save_composite(fig_comp, "Fig10_PR_Curves_Test" if cohort_tag == "test" else "Fig10S_PR_Curves_OOF")

    # -----------------------------------------------------------------------
    # FIG 11: META-LEARNER WEIGHTS (exact original Fig 11) + CALIBRATION
    # -----------------------------------------------------------------------
    print("[4/10] Fig 11 — Meta-Learner Weights & Calibration...")
    w_groups = [
        ("Swin-Tiny",       w_swin,                                                          C_SWIN_BAR),
        ("EfficientNet-B0", df_meta_w.loc["EfficientNet-B0 (Seed42)", ["w_OCTh", "w_OCTv", "w_OCTA"]].to_numpy(dtype=float), C_EFFNET),
        ("VGG16",           df_meta_w.loc["VGG16 (Seed42)",           ["w_OCTh", "w_OCTv", "w_OCTA"]].to_numpy(dtype=float), C_VGG),
        ("RETFound-OCT",    df_meta_w.loc["RETFound-OCT (Seed42)",    ["w_OCTh", "w_OCTv", "w_OCTA"]].to_numpy(dtype=float), C_RETFOUND),
    ]

    def _draw_meta_weights(ax):
        x = np.arange(3)
        width = 0.19
        for j, (lbl, vals, col) in enumerate(w_groups):
            offs = x + (j - 1.5) * width
            ax.bar(offs, vals, width=width, color=col, edgecolor="none", label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([r"OCT$_{\mathrm{h}}$", r"OCT$_{\mathrm{v}}$", "OCTA"], fontsize=10.5)
        ax.set_ylabel("Meta-Learner Weight")
        ax.set_ylim(0, 2.75)
        ax.set_yticks(np.arange(0.0, 2.6, 0.5))
        style_l_axes(ax)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
                  fontsize=8.8, handlelength=1.2, columnspacing=1.1)

    def _draw_calibration(ax):
        ax.plot([0, 1], [0, 1], color="#666666", ls="--", lw=1.0, label="Ideal")
        cal_specs = [
            ("Calibrated (OOF)",  y_oof,  oof_s3["prob_MetaLR_3Mod_Calib"].to_numpy(),    C_SWIN_LINE, "s", "-"),
            ("Calibrated (Test)", y_test, test_s3["prob_MetaLR_3Mod_Calib"].to_numpy(),   C_VGG,       "o", "-"),
            ("Balanced (OOF)",    y_oof,  oof_s3["prob_MetaLR_3Mod_Balanced"].to_numpy(),  C_EFFNET,    "^", "--"),
            ("Balanced (Test)",   y_test, test_s3["prob_MetaLR_3Mod_Balanced"].to_numpy(), C_E2E,      "v", ":"),
        ]
        for lbl, ya, pa, col, mk, ls in cal_specs:
            ece, bx, by = compute_ece_bins(ya, pa, n_bins=10)
            ax.plot(bx, by, color=col, marker=mk, ls=ls, lw=1.6, markersize=5.0, label=f"{lbl} ({ece:.3f})")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xticks(np.arange(0.0, 1.01, 0.2))
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Fraction")
        style_box_axes(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8.4)

    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    _draw_meta_weights(ax)
    panels["fig11_weights"] = save_panel(fig, "fig11_weights")

    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    _draw_calibration(ax)
    panels["fig11_calib"] = save_panel(fig, "fig11_calib")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    _draw_meta_weights(axes[0])
    axes[0].text(0.5, -0.19, "(a)", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_calibration(axes[1])
    axes[1].text(0.5, -0.19, "(b)", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)
    fig.tight_layout(w_pad=2.2)
    save_composite(fig, "Fig11_MetaWeights_and_Calibration")

    # -----------------------------------------------------------------------
    # FIG 12a / 12b / 12c: SCORE-CAM COMPOSITES (exact original Fig 12 clean style)
    # -----------------------------------------------------------------------
    print("[5/10] Fig 12a/12b/12c — Score-CAM Clean Minimal Composites...")

    def _build_scorecam_composite(case_cols, row_labels, col_group_headers, sub_headers, stem, figsize):
        nrows = len(row_labels)
        ncols = len(case_cols)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, gridspec_kw={"wspace": 0.04, "hspace": 0.04})
        for r in range(nrows):
            for c in range(ncols):
                ax = axes[r, c]
                im = Image.open(case_cols[c][r])
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0 and sub_headers:
                    ax.set_title(sub_headers[c], fontsize=9.5, pad=4)
                if c == 0:
                    ax.set_ylabel(row_labels[r], fontsize=10.5, labelpad=6)
        fig.canvas.draw()
        for grp_label, c_start, c_end in col_group_headers:
            p0 = axes[0, c_start].get_position()
            p1 = axes[0, c_end].get_position()
            xm = 0.5 * (p0.x0 + p1.x1)
            y_top = p0.y1 + 0.065
            fig.text(xm, y_top, grp_label, ha="center", va="bottom", fontsize=11.5)
        save_composite(fig, stem)

    def _sc_tile(folder, prefix, mod_code):
        d = os.path.join(SCORECAM_IND, folder)
        return [
            os.path.join(d, f"{prefix}_{mod_code}_0_original.png"),
            os.path.join(d, f"{prefix}_{mod_code}_1_class0_inactive.png"),
            os.path.join(d, f"{prefix}_{mod_code}_2_class1_active.png"),
        ]

    # Fig 12a: Exact original 3x6 layout (OCTh TP/TN, OCTv TP/TN, OCTA TP/TN)
    tp_p = "TP_6007880_OD_20161221"
    tn_p = "TN_3494273_OS_20220609"
    cols_12a = [
        _sc_tile("core", tp_p, "OCT0"), _sc_tile("core", tn_p, "OCT0"),
        _sc_tile("core", tp_p, "OCT1"), _sc_tile("core", tn_p, "OCT1"),
        _sc_tile("core", tp_p, "OCTA3"), _sc_tile("core", tn_p, "OCTA3"),
    ]
    _build_scorecam_composite(
        cols_12a, ["Original", "Inactive", "Active"],
        [(r"OCT$_{\mathrm{h}}$", 0, 1), (r"OCT$_{\mathrm{v}}$", 2, 3), ("OCTA", 4, 5)],
        ["TP", "TN", "TP", "TN", "TP", "TN"],
        "Fig12a_ScoreCAM_TP_TN_OriginalLayout", figsize=(9.8, 5.1)
    )

    # Fig 12b: Paired TP / FP / FN / TN (4 cases x 3 modalities = 12 cols, 3 rows)
    fp_p = "FP_2648007_OS_20210922"
    fn_p = "FN_3253750_OS_20161226"
    cols_12b = []
    for pref in [tp_p, fp_p, fn_p, tn_p]:
        for mc in ["OCT0", "OCT1", "OCTA3"]:
            cols_12b.append(_sc_tile("core", pref, mc))
    _build_scorecam_composite(
        cols_12b, ["Original", "Inactive", "Active"],
        [("TP", 0, 2), ("FP", 3, 5), ("FN", 6, 8), ("TN", 9, 11)],
        [r"OCT$_{\mathrm{h}}$", r"OCT$_{\mathrm{v}}$", "OCTA"] * 4,
        "Fig12b_ScoreCAM_Paired_TP_FP_FN_TN", figsize=(14.4, 4.1)
    )

    # Fig 12c: Complementarity (3 Rescues + 1 FP Suppression)
    comp_cases = [
        ("Rescue 1", "RESCUE_1_5295083_OD_20161013"),
        ("Rescue 2", "RESCUE_2_6007880_OD_20170801"),
        ("Rescue 3", "RESCUE_3_6124713_OD_20181030"),
        ("FP Supp.", "FP_SUPP_3494273_OS_20180910"),
    ]
    cols_12c = []
    for _, pref in comp_cases:
        for mc in ["OCT0", "OCT1", "OCTA3"]:
            cols_12c.append(_sc_tile("complementarity", pref, mc))
    _build_scorecam_composite(
        cols_12c, ["Original", "Inactive", "Active"],
        [(lbl, 3 * i, 3 * i + 2) for i, (lbl, _) in enumerate(comp_cases)],
        [r"OCT$_{\mathrm{h}}$", r"OCT$_{\mathrm{v}}$", "OCTA"] * 4,
        "Fig12c_ScoreCAM_Complementarity", figsize=(14.4, 4.1)
    )

    # -----------------------------------------------------------------------
    # FIG 13: PATIENT-LEVEL LONGITUDINAL DISTRIBUTION (1x2, minimal words)
    # -----------------------------------------------------------------------
    print("[6/10] Fig 13 — Patient Distribution...")
    g_tr = man[man["split_set"] == "train_valid"].groupby("patient_id").agg(n=("exam_key", "count"), act=("y_true", "sum")).reset_index()
    g_te = man[man["split_set"] == "test"].groupby("patient_id").agg(n=("exam_key", "count"), act=("y_true", "sum")).reset_index()

    def _draw_pat_hist(ax):
        bins = np.arange(0, 68, 5)
        ax.hist(g_tr["n"], bins=bins, color=C_VGG, alpha=0.85, edgecolor="white", lw=0.7, label="Train/Val (n = 77)")
        ax.hist(g_te["n"], bins=bins, color=C_EFFNET, alpha=0.85, edgecolor="white", lw=0.7, label="Test (n = 11)")
        ax.axvline(g_tr["n"].median(), color="#4D7BA3", ls="--", lw=1.2)
        ax.axvline(g_te["n"].median(), color="#A83C38", ls="--", lw=1.2)
        ax.set_xlabel("Examinations per Patient")
        ax.set_ylabel("Number of Patients")
        style_l_axes(ax)
        ax.legend(frameon=False, fontsize=9.2)

    def _draw_pat_test(ax):
        g_te_s = g_te.sort_values("n", ascending=True).reset_index(drop=True)
        yp = np.arange(len(g_te_s))
        inact = g_te_s["n"] - g_te_s["act"]
        ax.barh(yp, inact, color="#BDD5EA", edgecolor="none", height=0.72, label="Inactive (98)")
        ax.barh(yp, g_te_s["act"], left=inact, color=C_EFFNET, edgecolor="none", height=0.72, label="Active (21)")
        ax.set_yticks(yp)
        ax.set_yticklabels([f"P{i+1:02d}" for i in range(len(g_te_s))], fontsize=9.0)
        for i, (tot, a) in enumerate(zip(g_te_s["n"], g_te_s["act"])):
            ax.text(tot + 0.5, i, f"{tot} ({a})", va="center", fontsize=8.5, color="#333333")
        ax.set_xlim(0, 34)
        ax.set_xlabel("Paired Examinations")
        style_l_axes(ax)
        ax.legend(loc="lower right", frameon=False, fontsize=9.2)

    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    _draw_pat_hist(ax)
    panels["fig13_hist"] = save_panel(fig, "fig13_hist")

    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    _draw_pat_test(ax)
    panels["fig13_test"] = save_panel(fig, "fig13_test")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    _draw_pat_hist(axes[0])
    axes[0].text(0.5, -0.19, "(a)", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_pat_test(axes[1])
    axes[1].text(0.5, -0.19, "(b)", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)
    fig.tight_layout(w_pad=2.2)
    save_composite(fig, "Fig13_Patient_Distribution")

    # -----------------------------------------------------------------------
    # FIG 14: DECISION CURVE ANALYSIS (1x2, minimal words)
    # -----------------------------------------------------------------------
    print("[7/10] Fig 14 — Decision Curve Analysis...")
    pts_grid = np.linspace(0.01, 0.50, 100)
    dca_specs = [
        ("MetaLR_3Mod_Calib", "Meta-learner", C_SWIN_LINE, 2.2, "-"),
        ("OCT0",              r"OCT$_{\mathrm{h}}$", C_VGG, 1.5, "-"),
        ("OCT1",              r"OCT$_{\mathrm{v}}$", C_RETFOUND, 1.5, "-"),
        ("OCTA3",             "OCTA",         C_EFFNET, 1.5, "-"),
    ]

    def _draw_dca(ax, df_c, y_c):
        prev = float(y_c.mean())
        nb_all = [prev - (1.0 - prev) * (t / (1.0 - t)) for t in pts_grid]
        ax.plot(pts_grid, nb_all, color="#555555", ls="--", lw=1.1, label="Treat All")
        ax.axhline(0.0, color="#222222", ls=":", lw=1.0, label="Treat None")
        for m, lbl, col, lw, ls in dca_specs:
            p = df_c[f"prob_{m}"].to_numpy(dtype=float)
            nbs = [net_benefit(y_c, p, t) for t in pts_grid]
            ax.plot(pts_grid, nbs, color=col, lw=lw, ls=ls, label=lbl, zorder=8 if m.startswith("Meta") else 4)
        ax.axvline(oof_youden_thr["MetaLR_3Mod_Calib"], color="#444444", ls="-.", lw=0.9, alpha=0.8)
        ax.axvline(thr_boot95, color="#888888", ls=":", lw=1.0, alpha=0.85)
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(-0.04, prev + 0.03)
        ax.set_xlabel("Threshold Probability")
        ax.set_ylabel("Net Benefit")
        style_box_axes(ax)

    dca_handles = [
        Line2D([0], [0], color=col, lw=lw, ls=ls) for _, _, col, lw, ls in dca_specs
    ] + [
        Line2D([0], [0], color="#555555", ls="--", lw=1.1),
        Line2D([0], [0], color="#222222", ls=":", lw=1.0),
    ]
    dca_labels = ["Meta-learner", r"OCT$_{\mathrm{h}}$", r"OCT$_{\mathrm{v}}$", "OCTA", "Treat All", "Treat None"]
    panels["fig14_legend"] = make_legend_strip(dca_handles, dca_labels, ncol=6, path_name="fig14_legend", fontsize=9.5)

    for tag, df_c, y_c in [("fig14_oof", oof_s3, y_oof), ("fig14_test", test_s3, y_test)]:
        fig, ax = plt.subplots(figsize=(5.0, 3.55))
        _draw_dca(ax, df_c, y_c)
        panels[tag] = save_panel(fig, tag)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    _draw_dca(axes[0], oof_s3, y_oof)
    axes[0].text(0.5, -0.20, "(a)", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_dca(axes[1], test_s3, y_test)
    axes[1].text(0.5, -0.20, "(b)", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)
    fig.legend(dca_handles, dca_labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=6, frameon=True, edgecolor="#666666", fancybox=False, fontsize=9.0, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.0)
    save_composite(fig, "Fig14_Decision_Curve_Analysis")

    # -----------------------------------------------------------------------
    # FIG 15: ARCHITECTURE BENCHMARK — SINGLE-MOD vs FUSION + PARAM SCALE
    #         (Excluding ConvNeXt-Tiny)
    # -----------------------------------------------------------------------
    print("[8/10] Fig 15 — Single-Mod vs. Fusion AUROC & Parameter Scale...")
    backbones = [
        ("Swin-Tiny (3-Seed Ens)",   "Swin-Tiny\n(3-Seed)"),
        ("Swin-Tiny (Seed42)",       "Swin-Tiny\n(S42)"),
        ("RETFound-OCT (Seed42)",    "RETFound\n(303M)"),
        ("VGG16 (Seed42)",           "VGG16\n(134M)"),
        ("EfficientNet-B0 (Seed42)", "EffNet-B0\n(4M)"),
    ]
    mod_bar_specs = [
        ("OCTh",    r"OCT$_{\mathrm{h}}$", C_VGG),
        ("OCTv",    r"OCT$_{\mathrm{v}}$", C_RETFOUND),
        ("OCTA",    "OCTA",                C_EFFNET),
        ("Meta-LR", "Meta-learner",        C_SWIN_BAR),
    ]

    def _draw_auroc_bars(ax, df_src, ylim):
        x = np.arange(len(backbones))
        w = 0.19
        for j, (mkey, mlbl, col) in enumerate(mod_bar_specs):
            vals, lo_e, hi_e = [], [], []
            for bkey, _ in backbones:
                v, lo, hi = parse_ci(df_src.loc[f"{bkey} | {mkey}", "AUROC"])
                vals.append(v)
                lo_e.append(max(0.0, v - lo))
                hi_e.append(max(0.0, hi - v))
            offs = x + (j - 1.5) * w
            ax.bar(offs, vals, width=w, color=col, edgecolor="#555555", lw=0.45,
                   yerr=[lo_e, hi_e], capsize=2.0, error_kw={"lw": 0.75, "ecolor": "#444444"}, label=mlbl)
        ve, loe, hie = parse_ci(df_src.loc[e2e_col, "AUROC"])
        xe = len(backbones) - 0.12
        ax.bar([xe], [ve], width=0.36, color=C_E2E, edgecolor="#555555", lw=0.45,
               yerr=[[max(0.0, ve - loe)], [max(0.0, hie - ve)]], capsize=2.2,
               error_kw={"lw": 0.75, "ecolor": "#444444"}, label="E2E Swin")
        v_ref, _, _ = parse_ci(df_src.loc["Swin-Tiny (3-Seed Ens) | Meta-LR", "AUROC"])
        ax.axhline(v_ref, color=C_SWIN_LINE, ls="--", lw=1.0, alpha=0.85)
        ax.set_xticks(list(x) + [xe])
        ax.set_xticklabels([b[1] for b in backbones] + ["E2E\nSwin"], fontsize=8.6)
        ax.set_ylim(*ylim)
        ax.set_ylabel("AUROC")
        style_l_axes(ax)

    def _draw_param_scale(ax):
        pts = [
            ("Swin-Tiny (3-Seed Ens) | Meta-LR",        "Swin-Tiny (3-Seed)", C_SWIN_LINE, "*", 210, 82.5,  (210.0, 0.975), "center"),
            ("Swin-Tiny (Seed42) | Meta-LR",            "Swin-Tiny (S42)",    C_SWIN42,    "s", 70,  82.5,  (34.0,  0.952), "right"),
            ("RETFound-OCT (Seed42) | Meta-LR",         "RETFound-OCT",       C_RETFOUND,  "D", 75,  910.0, (420.0, 0.960), "center"),
            ("E2E Swin-Tiny CrossAttn+Concat (Seed42)", "E2E Swin",           C_E2E,       "v", 80,  87.9,  (42.0,  0.914), "center"),
            ("VGG16 (Seed42) | Meta-LR",                "VGG16",              C_VGG,       "^", 80,  402.8, (250.0, 0.916), "center"),
            ("EfficientNet-B0 (Seed42) | Meta-LR",      "EfficientNet-B0",    C_EFFNET,    "o", 75,  12.0,  (21.0,  0.935), "left"),
        ]
        for k, lbl, col, mk, ms, pm, (tx, ty), ha in pts:
            v, lo, hi = parse_ci(df_oof_sum.loc[k, "AUROC"])
            ax.errorbar([pm], [v], yerr=[[v - lo], [hi - v]], fmt="none", ecolor=col, elinewidth=1.2, capsize=3.5, zorder=4)
            ax.scatter([pm], [v], s=ms, color=col, marker=mk, edgecolor="#333333", lw=0.75, zorder=8)
            ax.annotate(f"{lbl}\n({v:.3f})", xy=(pm, v), xytext=(tx, ty),
                        fontsize=8.1, color="#222222", ha=ha, va="center", zorder=10,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=1.2),
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7))
        ax.set_xscale("log")
        ax.set_xlim(7, 1600)
        ax.set_ylim(0.892, 0.988)
        ax.set_xticks([10, 30, 82.5, 200, 403, 910])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xticklabels(["10M", "30M", "82.5M", "200M", "403M", "910M"], fontsize=8.8)
        ax.set_xlabel("Total Parameters (Log Scale)")
        ax.set_ylabel("OOF AUROC")
        style_box_axes(ax)

    f15_handles = [Patch(facecolor=c, edgecolor="#555555", lw=0.45) for _, _, c in mod_bar_specs] + [
        Patch(facecolor=C_E2E, edgecolor="#555555", lw=0.45)
    ]
    f15_labels = [l for _, l, _ in mod_bar_specs] + ["E2E Swin"]
    panels["fig15_legend"] = make_legend_strip(f15_handles, f15_labels, ncol=5, path_name="fig15_legend", fontsize=9.6)

    fig, ax = plt.subplots(figsize=(5.3, 3.45))
    _draw_auroc_bars(ax, df_oof_sum, (0.65, 1.01))
    panels["fig15_oof_bar"] = save_panel(fig, "fig15_oof_bar")

    fig, ax = plt.subplots(figsize=(5.3, 3.45))
    _draw_auroc_bars(ax, df_test_sum, (0.50, 1.03))
    panels["fig15_test_bar"] = save_panel(fig, "fig15_test_bar")

    fig, ax = plt.subplots(figsize=(5.3, 3.45))
    _draw_param_scale(ax)
    panels["fig15_param"] = save_panel(fig, "fig15_param")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0))
    _draw_auroc_bars(axes[0], df_oof_sum, (0.65, 1.01))
    axes[0].text(0.5, -0.23, "(a)", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_auroc_bars(axes[1], df_test_sum, (0.50, 1.03))
    axes[1].text(0.5, -0.23, "(b)", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_param_scale(axes[2])
    axes[2].text(0.5, -0.23, "(c)", transform=axes[2].transAxes, ha="center", va="top", fontsize=10.5)
    fig.legend(f15_handles, f15_labels, loc="upper center", bbox_to_anchor=(0.35, 1.02),
               ncol=5, frameon=True, edgecolor="#666666", fancybox=False, fontsize=9.0, columnspacing=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.8)
    save_composite(fig, "Fig15_Baseline_AUROC_and_Scale")

    # -----------------------------------------------------------------------
    # FIG 16: SENSITIVITY & SPECIFICITY (% + EXACT FRACTION, minimal words)
    # -----------------------------------------------------------------------
    print("[9/10] Fig 16 — Sensitivity & Specificity (% + Fraction)...")
    fus_rows = [
        ("Swin-Tiny (3-Seed Ens) | Meta-LR",        "Swin-Tiny (3-Seed)"),
        ("Swin-Tiny (Seed42) | Meta-LR",            "Swin-Tiny (S42)"),
        ("RETFound-OCT (Seed42) | Meta-LR",         "RETFound-OCT"),
        ("E2E Swin-Tiny CrossAttn+Concat (Seed42)", "E2E Swin"),
        ("VGG16 (Seed42) | Meta-LR",                "VGG16"),
        ("EfficientNet-B0 (Seed42) | Meta-LR",      "EfficientNet-B0"),
    ]

    def _draw_sens_spec(ax, df_src, n_pos, n_neg, show_ylabels=True):
        yp = np.arange(len(fus_rows))[::-1]
        bh = 0.35
        se_v, sp_v, se_t, sp_t = [], [], [], []
        for k, _ in fus_rows:
            r = df_src.loc[k]
            tp, fp, fn, tn = parse_cm(r["TP_FP_FN_TN"])
            se = 100.0 * float(r["Sens"])
            sp = 100.0 * float(r["Spec"])
            se_v.append(se)
            sp_v.append(sp)
            se_t.append(f"{se:.1f}% ({tp}/{n_pos})")
            sp_t.append(f"{sp:.1f}% ({tn}/{n_neg})")
        ax.barh(yp + bh / 2, se_v, height=bh, color=C_EFFNET, edgecolor="none", label="Sensitivity")
        ax.barh(yp - bh / 2, sp_v, height=bh, color=C_VGG, edgecolor="none", label="Specificity")
        for y0, se, st, sp, spt in zip(yp, se_v, se_t, sp_v, sp_t):
            ax.text(se + 1.4, y0 + bh / 2, st, va="center", ha="left", fontsize=8.8, color="#222222")
            ax.text(sp + 1.4, y0 - bh / 2, spt, va="center", ha="left", fontsize=8.8, color="#222222")
        ax.set_xlim(0, 134)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Percentage (%)")
        ax.set_yticks(yp)
        if show_ylabels:
            ax.set_yticklabels([x[1] for x in fus_rows], fontsize=9.6)
        else:
            ax.set_yticklabels([])
        ax.axvline(80, color="#888888", ls=":", lw=0.8)
        ax.axvline(90, color="#888888", ls="--", lw=0.8)
        style_l_axes(ax)

    f16_handles = [Patch(facecolor=C_EFFNET), Patch(facecolor=C_VGG)]
    f16_labels = ["Sensitivity", "Specificity"]
    panels["fig16_legend"] = make_legend_strip(f16_handles, f16_labels, ncol=2, path_name="fig16_legend", fontsize=10.0)

    fig, ax = plt.subplots(figsize=(5.8, 3.85))
    _draw_sens_spec(ax, df_oof_sum, 113, 760, show_ylabels=True)
    panels["fig16_oof"] = save_panel(fig, "fig16_oof")

    fig, ax = plt.subplots(figsize=(5.8, 3.85))
    _draw_sens_spec(ax, df_test_sum, 21, 98, show_ylabels=True)
    panels["fig16_test"] = save_panel(fig, "fig16_test")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    _draw_sens_spec(axes[0], df_oof_sum, 113, 760, show_ylabels=True)
    axes[0].text(0.5, -0.19, "(a)", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)
    _draw_sens_spec(axes[1], df_test_sum, 21, 98, show_ylabels=False)
    axes[1].text(0.5, -0.19, "(b)", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)
    fig.legend(f16_handles, f16_labels, loc="upper center", bbox_to_anchor=(0.53, 1.02),
               ncol=2, frameon=True, edgecolor="#666666", fancybox=False, fontsize=9.8)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.2)
    save_composite(fig, "Fig16_Fusion_Sens_Spec")

    return panels


# ===========================================================================
# PART 2: BUILD EDITABLE-LAYOUT POWERPOINT DECK
# ===========================================================================
def add_text(slide, left, top, width, height, text, size=14, bold=False, italic=False,
             color=(0x1A, 0x1A, 0x1A), align=PP_ALIGN.CENTER, font="Times New Roman",
             subscript_after=None, rotation=0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    if rotation:
        tb.rotation = rotation
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    if subscript_after is not None:
        base, sub = subscript_after
        r1 = p.add_run()
        r1.text = base
        r1.font.name = font
        r1.font.size = Pt(size)
        r1.font.bold = bold
        r1.font.color.rgb = RGBColor(*color)
        r2 = p.add_run()
        r2.text = sub
        r2.font.name = font
        r2.font.size = Pt(max(8, int(round(size * 0.72))))
        r2.font.bold = bold
        r2.font.color.rgb = RGBColor(*color)
        # Apply true PowerPoint subscript via XML baseline
        r2._r.get_or_add_rPr().set("baseline", "-25000")
    else:
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = RGBColor(*color)
    return tb


def add_pic_fit(slide, img_path, box_l, box_t, box_w, box_h):
    """Insert image preserving exact aspect ratio, centered inside (box_l, box_t, box_w, box_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ar = iw / ih
    if box_w / box_h > ar:
        h = box_h
        w = h * ar
    else:
        w = box_w
        h = w / ar
    l = box_l + (box_w - w) / 2.0
    t = box_t + (box_h - h) / 2.0
    return slide.shapes.add_picture(img_path, Inches(l), Inches(t), width=Inches(w), height=Inches(h))


def add_slide_tag(slide, tag_text, note_text):
    # Subtle light-gray guide tag at very top margin (easy to delete before export)
    add_text(slide, 0.35, 0.12, 12.6, 0.28, tag_text, size=9.5, italic=True,
             color=(0x88, 0x88, 0x88), align=PP_ALIGN.LEFT, font="Times New Roman")
    slide.notes_slide.notes_text_frame.text = note_text


def build_editable_pptx(panels):
    print("[10/10] Building Editable-Layout PowerPoint Deck...")
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -----------------------------------------------------------------------
    # SLIDE 1: Cover & Visual Style Guide
    # -----------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    add_text(s1, 0.8, 0.85, 11.7, 0.75,
             "Manuscript Figures — Editable Layout Deck",
             size=30, bold=True, color=(0x1A, 0x1A, 0x1A), align=PP_ALIGN.LEFT)
    add_text(s1, 0.8, 1.55, 11.7, 0.55,
             "Minimal-Word Style Matched to Original IEEE JBHI Manuscript (mCNV_JBHI_Final_04.pdf)",
             size=15, italic=True, color=(0x55, 0x55, 0x55), align=PP_ALIGN.LEFT)

    # Color swatch bar matching original manuscript
    swatches = [
        ("Swin-Tiny",       (0xEC, 0xDC, 0x8C), "#ECDC8C / #D6B83E"),
        ("EfficientNet-B0", (0xD4, 0x60, 0x5C), "#D4605C"),
        ("VGG16",           (0x84, 0xB0, 0xD4), "#84B0D4"),
        ("RETFound-OCT",    (0x76, 0xB0, 0x8E), "#76B08E"),
        ("E2E Swin",        (0x9D, 0x84, 0xB7), "#9D84B7"),
        ("Confusion Map",   (0x1C, 0x40, 0xAC), "#1C40AC"),
        ("Val Curve",       (0xE6, 0x48, 0x48), "#E64848"),
    ]
    add_text(s1, 0.8, 2.35, 11.7, 0.35, "Color Palette & Typography (Times New Roman / Liberation Serif)",
             size=13, bold=True, color=(0x33, 0x33, 0x33), align=PP_ALIGN.LEFT)
    for i, (name, rgb, hx) in enumerate(swatches):
        x0 = 0.8 + i * 1.68
        shp = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x0), Inches(2.78), Inches(1.48), Inches(0.45))
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor(*rgb)
        shp.line.color.rgb = RGBColor(0x66, 0x66, 0x66)
        shp.line.width = Pt(0.5)
        add_text(s1, x0, 3.27, 1.48, 0.25, name, size=10.5, bold=True, align=PP_ALIGN.CENTER)
        add_text(s1, x0, 3.50, 1.48, 0.22, hx, size=8.5, color=(0x66, 0x66, 0x66), align=PP_ALIGN.CENTER)

    # Index of slides + editing instructions (clean 2-column layout)
    guide_top = (
        "How to Edit Layout in PowerPoint:\n"
        "• Every sub-panel plot, legend strip, Score-CAM tile, and panel label ((a), (b), OCTh, TP/TN) is an independent object.\n"
        "• Drag, resize, align, or retype labels freely; delete the light-gray top guide line before exporting (Select All -> Save as Picture / PDF).\n"
        "• Ready-to-paste IEEE captions are stored in each slide's Speaker Notes. (ConvNeXt-Tiny excluded; reserved for follow-up multi-center study.)"
    )
    add_text(s1, 0.8, 3.92, 11.7, 1.15, guide_top, size=11.0, color=(0x22, 0x22, 0x22), align=PP_ALIGN.LEFT)

    col_left = (
        "Slide 2:  Fig. 7   — Learning Curves (2×3: OCTh, OCTv, OCTA)\n"
        "Slide 3:  Fig. 8   — Confusion Matrices, Held-Out Test (1×4)\n"
        "Slide 4:  Fig. 8S  — Confusion Matrices, 5-Fold OOF CV (1×4)\n"
        "Slide 5:  Fig. 9   — ROC Curves, Held-Out Test (2×2)\n"
        "Slide 6:  Fig. 9S  — ROC Curves, 5-Fold OOF CV (2×2)\n"
        "Slide 7:  Fig. 10  — Precision-Recall Curves, Held-Out Test (2×2)\n"
        "Slide 8:  Fig. 10S — Precision-Recall Curves, 5-Fold OOF CV (2×2)\n"
        "Slide 9:  Fig. 11  — Meta-Learner Weights & Calibration (1×2)"
    )
    col_right = (
        "Slide 10: Fig. 12a — Score-CAM TP vs. TN (Original 3×6 Tiles)\n"
        "Slide 11: Fig. 12b — Score-CAM Paired TP / FP / FN / TN (36 Tiles)\n"
        "Slide 12: Fig. 12c — Score-CAM Complementarity (36 Tiles)\n"
        "Slide 13: Fig. 13  — Patient-Level Exam Distribution (1×2)\n"
        "Slide 14: Fig. 14  — Decision Curve Analysis (1×2)\n"
        "Slide 15: Fig. 15  — Baseline AUROC & Parameter Scale (1×3)\n"
        "Slide 16: Fig. 16  — Fusion Sensitivity & Specificity (1×2)"
    )
    add_text(s1, 0.8, 5.15, 5.75, 2.05, col_left, size=10.8, color=(0x22, 0x22, 0x22), align=PP_ALIGN.LEFT)
    add_text(s1, 6.75, 5.15, 5.75, 2.05, col_right, size=10.8, color=(0x22, 0x22, 0x22), align=PP_ALIGN.LEFT)

    # -----------------------------------------------------------------------
    # SLIDE 2: FIG 7 — LEARNING CURVES (2x3)
    # -----------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_slide_tag(
        s2, "Fig. 7 — Learning Curves (2×3 Editable Layout)",
        "Fig. 7. Learning curves of the locked Stage 3 Swin-Tiny base models across imaging modalities "
        "(5-fold patient-grouped CV mean ± SD). Top row (a)–(c): accuracy; bottom row (d)–(f): binary cross-entropy loss "
        "for (a, d) OCTh, (b, e) OCTv, and (c, f) OCTA. Black lines denote training sets and red lines denote validation sets."
    )
    add_pic_fit(s2, panels["fig7_legend"], 4.4, 0.45, 4.5, 0.42)
    mods7 = [("OCTh", ("OCT", "h")), ("OCTv", ("OCT", "v")), ("OCTA", None)]
    for j, (mk, sub) in enumerate(mods7):
        x0 = 0.65 + j * 4.10
        if sub:
            add_text(s2, x0 + 0.22, 0.92, 3.65, 0.34, "", size=15, subscript_after=sub)
        else:
            add_text(s2, x0 + 0.22, 0.92, 3.65, 0.34, "OCTA", size=15)
        add_pic_fit(s2, panels[f"fig7_acc_{mk}"], x0, 1.28, 3.85, 2.55)
        add_text(s2, x0 + 0.22, 3.83, 3.65, 0.30, f"({chr(97 + j)})", size=13)
        add_pic_fit(s2, panels[f"fig7_loss_{mk}"], x0, 4.22, 3.85, 2.55)
        add_text(s2, x0 + 0.22, 6.78, 3.65, 0.30, f"({chr(100 + j)})", size=13)

    # -----------------------------------------------------------------------
    # SLIDES 3 & 4: FIG 8 (TEST) & FIG 8S (OOF) — CONFUSION MATRICES (1x4)
    # -----------------------------------------------------------------------
    for tag, slide_lbl, caption in [
        ("fig8_test", "Fig. 8 — Confusion Matrices, Held-Out Test (N = 119; 1×4 Editable Layout)",
         "Fig. 8. Confusion matrices on the controlled paired held-out test set (11 patients, N = 119 exams: 21 active, 98 inactive) "
         "using OOF-locked Youden thresholds for OCTh, OCTv, OCTA, and the calibrated logistic-regression meta-learner (C = 0.3)."),
        ("fig8s_oof", "Fig. 8S — Confusion Matrices, 5-Fold OOF CV (N = 873; 1×4 Editable Layout)",
         "Fig. 8S. Out-of-fold confusion matrices across the 77-patient 5-fold patient-grouped CV cohort (N = 873 paired exams: "
         "113 active, 760 inactive) using OOF Youden thresholds for OCTh, OCTv, OCTA, and the meta-learner."),
    ]:
        sl = prs.slides.add_slide(blank)
        add_slide_tag(sl, slide_lbl, caption)
        items = [("OCTh", ("OCT", "h"), None), ("OCTv", ("OCT", "v"), None),
                 ("OCTA", None, "OCTA"), ("Meta", None, "Meta-learner")]
        for j, (mk, sub, txt) in enumerate(items):
            x0 = 0.45 + j * 3.16
            if sub:
                add_text(sl, x0, 1.65, 2.95, 0.40, "", size=16, subscript_after=sub)
            else:
                add_text(sl, x0, 1.65, 2.95, 0.40, txt, size=16)
            add_pic_fit(sl, panels[f"{tag}_{mk}"], x0, 2.12, 2.98, 2.85)
            add_text(sl, x0, 5.05, 2.95, 0.32, f"({chr(97 + j)})", size=13)

    # -----------------------------------------------------------------------
    # SLIDES 5, 6, 7, 8: FIG 9/9S (ROC) & FIG 10/10S (PR) — Exact 2x2 Layout
    # -----------------------------------------------------------------------
    roc_pr_slides = [
        ("fig9_test", "Fig. 9 — ROC Curves, Held-Out Test (2×2 Editable Layout)",
         "Fig. 9. Receiver operating characteristic (ROC) curves on the paired held-out test set (N = 119) comparing "
         "Swin-Tiny (3-seed), EfficientNet-B0, VGG16, and RETFound-OCT across (a) OCTh, (b) OCTv, (c) OCTA, and "
         "(d) the stacking meta-learner (with end-to-end 3-branch Swin CrossAttn+Concat)."),
        ("fig9_oof", "Fig. 9S — ROC Curves, 5-Fold OOF CV (2×2 Editable Layout)",
         "Fig. 9S. Out-of-fold ROC curves across the 77-patient 5-fold CV cohort (N = 873) for (a) OCTh, (b) OCTv, "
         "(c) OCTA, and (d) the stacking meta-learner and E2E Swin baseline."),
        ("fig10_test", "Fig. 10 — Precision-Recall Curves, Held-Out Test (2×2 Editable Layout)",
         "Fig. 10. Precision-recall (PR) curves on the paired held-out test set (N = 119; prevalence = 0.176) comparing "
         "Swin-Tiny (3-seed), EfficientNet-B0, VGG16, and RETFound-OCT across (a) OCTh, (b) OCTv, (c) OCTA, and "
         "(d) the stacking meta-learner (with E2E Swin)."),
        ("fig10_oof", "Fig. 10S — Precision-Recall Curves, 5-Fold OOF CV (2×2 Editable Layout)",
         "Fig. 10S. Out-of-fold PR curves across the 77-patient 5-fold CV cohort (N = 873; prevalence = 0.129) for "
         "(a) OCTh, (b) OCTv, (c) OCTA, and (d) the stacking meta-learner and E2E Swin baseline."),
    ]
    for prefix, sl_tag, cap in roc_pr_slides:
        sl = prs.slides.add_slide(blank)
        add_slide_tag(sl, sl_tag, cap)
        add_pic_fit(sl, panels["fig9_10_legend"], 2.35, 0.42, 8.6, 0.42)
        grid_items = [
            ("OCTh",    0, 0, "(a)"),
            ("OCTv",    0, 1, "(b)"),
            ("OCTA",    1, 0, "(c)"),
            ("Meta-LR", 1, 1, "(d)"),
        ]
        for mod, r, c, sublbl in grid_items:
            x0 = 2.15 + c * 4.70
            y0 = 0.94 + r * 3.16
            add_pic_fit(sl, panels[f"{prefix}_{mod}"], x0, y0, 4.35, 2.82)
            add_text(sl, x0 + 0.22, y0 + 2.81, 4.15, 0.28, sublbl, size=13)

    # -----------------------------------------------------------------------
    # SLIDE 9: FIG 11 — META-LEARNER WEIGHTS & CALIBRATION (1x2)
    # -----------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_slide_tag(
        s9, "Fig. 11 — Meta-Learner Weight Distribution & Probability Calibration (1×2 Editable Layout)",
        "Fig. 11. (a) Learned standardized L2 logistic-regression meta-learner weights across OCTh, OCTv, and OCTA "
        "for Swin-Tiny (3-seed), EfficientNet-B0, VGG16, and RETFound-OCT. (b) Reliability diagram comparing "
        "calibrated (C = 0.3, unweighted) versus class-balanced meta-learners on 77-patient OOF CV and 11-patient test sets."
    )
    add_pic_fit(s9, panels["fig11_weights"], 0.65, 1.20, 5.85, 4.65)
    add_text(s9, 0.85, 5.95, 5.65, 0.34, "(a)", size=14)
    add_pic_fit(s9, panels["fig11_calib"], 6.85, 1.48, 5.85, 4.37)
    add_text(s9, 7.05, 5.95, 5.65, 0.34, "(b)", size=14)

    # -----------------------------------------------------------------------
    # SLIDE 10: FIG 12a — SCORE-CAM TP/TN (Exact Original 3x6 Editable Tile Grid!)
    # -----------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_slide_tag(
        s10, "Fig. 12a — Score-CAM TP vs. TN (Original 3×6 Layout; Every Tile & Label Editable)",
        "Fig. 12. Score-CAM visualizations (15-checkpoint Stage 3 Swin-Tiny ensemble) across OCTh, OCTv, and OCTA. "
        "Representative true positive (TP, exam 6007880_OD_20161221, P_meta = 0.988) and true negative (TN, exam "
        "3494273_OS_20220609, P_meta = 0.009) test cases. Rows show original images and Score-CAM heatmaps for "
        "inactive (Class 0) and active (Class 1) predictions."
    )
    tile_s = 1.78
    gap = 0.08
    x_start = 1.35
    y_start = 1.48
    tp_p = "TP_6007880_OD_20161221"
    tn_p = "TN_3494273_OS_20220609"
    cols_12a_spec = [
        ("OCT0", tp_p, "TP"), ("OCT0", tn_p, "TN"),
        ("OCT1", tp_p, "TP"), ("OCT1", tn_p, "TN"),
        ("OCTA3", tp_p, "TP"), ("OCTA3", tn_p, "TN"),
    ]
    # Top modality group headers
    for gi, (sub, txt) in enumerate([(("OCT", "h"), None), (("OCT", "v"), None), (None, "OCTA")]):
        gx = x_start + gi * 2 * (tile_s + gap)
        gw = 2 * tile_s + gap
        if sub:
            add_text(s10, gx, 0.68, gw, 0.38, "", size=16, subscript_after=sub)
        else:
            add_text(s10, gx, 0.68, gw, 0.38, txt, size=16)

    # Row labels (vertical rotated 270 deg)
    for ri, rlbl in enumerate(["Original", "Inactive", "Active"]):
        ry = y_start + ri * (tile_s + gap)
        add_text(s10, 0.42, ry + tile_s / 2 - 0.22, 1.15, 0.44, rlbl, size=14, rotation=270)

    # 18 individual movable tiles
    for ci, (mc, pref, subh) in enumerate(cols_12a_spec):
        cx = x_start + ci * (tile_s + gap)
        add_text(s10, cx, 1.08, tile_s, 0.32, subh, size=13)
        for ri, suf in enumerate(["0_original", "1_class0_inactive", "2_class1_active"]):
            cy = y_start + ri * (tile_s + gap)
            p_img = os.path.join(SCORECAM_IND, "core", f"{pref}_{mc}_{suf}.png")
            s10.shapes.add_picture(p_img, Inches(cx), Inches(cy), width=Inches(tile_s), height=Inches(tile_s))

    # -----------------------------------------------------------------------
    # SLIDES 11 & 12: FIG 12b (TP/FP/FN/TN) & FIG 12c (Complementarity) — 3x12 Editable Tiles
    # -----------------------------------------------------------------------
    sc_extended = [
        ("Fig. 12b — Score-CAM Paired Multimodal TP / FP / FN / TN (36 Editable Tiles)",
         "Fig. 12b. Paired multimodal Score-CAM visualizations across four independent test patients: "
         "TP (6007880_OD_20161221, P_meta = 0.988), FP (2648007_OS_20210922, fibrotic scar FP on OCT vs. OCTA 0.023), "
         "FN (3253750_OS_20161226, off-axis lesion detected by OCTv 0.253), and TN (3494273_OS_20220609, P_meta = 0.009).",
         "core",
         [("TP", tp_p), ("FP", "FP_2648007_OS_20210922"), ("FN", "FN_3253750_OS_20161226"), ("TN", tn_p)]),
        ("Fig. 12c — Score-CAM Multimodal Complementarity: Rescue & FP Suppression (36 Editable Tiles)",
         "Fig. 12c. Multimodal complementarity cases on held-out test set: three active lesions missed by OCTh alone "
         "but rescued by OCTv/OCTA (Rescue 1: 5295083_OD_20161013; Rescue 2: 6007880_OD_20170801; Rescue 3: "
         "6124713_OD_20181030) and one inactive case with OCTA artifact suppressed by structural OCT (FP Supp.: 3494273_OS_20180910).",
         "complementarity",
         [("Rescue 1", "RESCUE_1_5295083_OD_20161013"),
          ("Rescue 2", "RESCUE_2_6007880_OD_20170801"),
          ("Rescue 3", "RESCUE_3_6124713_OD_20181030"),
          ("FP Supp.", "FP_SUPP_3494273_OS_20180910")]),
    ]
    for sl_tag, cap, folder, cases4 in sc_extended:
        sl = prs.slides.add_slide(blank)
        add_slide_tag(sl, sl_tag, cap)
        ts = 0.94
        g_in = 0.03
        g_grp = 0.16
        x0_base = 0.92
        y0_base = 2.02
        for ri, rlbl in enumerate(["Original", "Inactive", "Active"]):
            ry = y0_base + ri * (ts + 0.06)
            add_text(sl, 0.12, ry + ts / 2 - 0.18, 0.90, 0.36, rlbl, size=12.5, rotation=270)
        for gi, (clbl, pref) in enumerate(cases4):
            gx = x0_base + gi * (3 * ts + 2 * g_in + g_grp)
            gw = 3 * ts + 2 * g_in
            add_text(sl, gx, 1.24, gw, 0.36, clbl, size=14, bold=True)
            for mi, (mc, sub, txt) in enumerate([("OCT0", ("OCT", "h"), None), ("OCT1", ("OCT", "v"), None), ("OCTA3", None, "OCTA")]):
                cx = gx + mi * (ts + g_in)
                if sub:
                    add_text(sl, cx, 1.64, ts, 0.30, "", size=11, subscript_after=sub)
                else:
                    add_text(sl, cx, 1.64, ts, 0.30, txt, size=11)
                for ri, suf in enumerate(["0_original", "1_class0_inactive", "2_class1_active"]):
                    cy = y0_base + ri * (ts + 0.06)
                    p_img = os.path.join(SCORECAM_IND, folder, f"{pref}_{mc}_{suf}.png")
                    sl.shapes.add_picture(p_img, Inches(cx), Inches(cy), width=Inches(ts), height=Inches(ts))

    # -----------------------------------------------------------------------
    # SLIDE 13: FIG 13 — PATIENT DISTRIBUTION (1x2)
    # -----------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_slide_tag(
        s13, "Fig. 13 — Patient-Level Longitudinal Exam Distribution (1×2 Editable Layout)",
        "Fig. 13. Patient-level longitudinal examination distribution across the controlled paired cohort. "
        "(a) Histogram of paired examinations per patient in the 77-patient Train/Val cohort (median 9.0, IQR 4.0–15.0) "
        "and 11-patient held-out test cohort (median 10.0, IQR 4.0–15.5). (b) Per-patient active and inactive exam counts in the test cohort."
    )
    add_pic_fit(s13, panels["fig13_hist"], 0.65, 1.35, 5.85, 4.60)
    add_text(s13, 0.85, 5.98, 5.65, 0.34, "(a)", size=14)
    add_pic_fit(s13, panels["fig13_test"], 6.85, 1.35, 5.85, 4.60)
    add_text(s13, 7.05, 5.98, 5.65, 0.34, "(b)", size=14)

    # -----------------------------------------------------------------------
    # SLIDE 14: FIG 14 — DECISION CURVE ANALYSIS (1x2)
    # -----------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_slide_tag(
        s14, "Fig. 14 — Decision Curve Analysis (1×2 Editable Layout)",
        "Fig. 14. Decision curve analysis comparing net clinical benefit of the stacking meta-learner against "
        "individual modalities (OCTh, OCTv, OCTA), Treat All, and Treat None across threshold probabilities 0.01–0.50 "
        "on (a) 77-patient 5-fold OOF CV (N = 873) and (b) 11-patient held-out test set (N = 119). Vertical lines mark "
        "the OOF-locked Youden (0.079) and rule-out (0.044) thresholds."
    )
    add_pic_fit(s14, panels["fig14_legend"], 1.9, 0.65, 9.5, 0.44)
    add_pic_fit(s14, panels["fig14_oof"], 0.65, 1.35, 5.85, 4.60)
    add_text(s14, 0.85, 5.98, 5.65, 0.34, "(a)", size=14)
    add_pic_fit(s14, panels["fig14_test"], 6.85, 1.35, 5.85, 4.60)
    add_text(s14, 7.05, 5.98, 5.65, 0.34, "(b)", size=14)

    # -----------------------------------------------------------------------
    # SLIDE 15: FIG 15 — BASELINE AUROC & PARAMETER SCALE (1x3)
    # -----------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_slide_tag(
        s15, "Fig. 15 — Single-Modality vs. Fusion AUROC & Parameter Efficiency (1×3 Editable Layout)",
        "Fig. 15. Controlled paired baseline comparison across Swin-Tiny (3-seed and Seed 42), RETFound-OCT (303M), "
        "VGG16 (134M), EfficientNet-B0 (4M), and end-to-end 3-branch Swin CrossAttn+Concat (87.9M). "
        "(a) 77-patient OOF CV AUROC with B = 5,000 patient-cluster 95% CIs. (b) 11-patient held-out test AUROC. "
        "(c) OOF AUROC versus total 3-branch parameter count (log scale)."
    )
    add_pic_fit(s15, panels["fig15_legend"], 1.0, 1.05, 7.6, 0.44)
    add_pic_fit(s15, panels["fig15_oof_bar"], 0.38, 1.95, 4.10, 3.20)
    add_text(s15, 0.58, 5.20, 3.90, 0.32, "(a)", size=14)
    add_pic_fit(s15, panels["fig15_test_bar"], 4.62, 1.95, 4.10, 3.20)
    add_text(s15, 4.82, 5.20, 3.90, 0.32, "(b)", size=14)
    add_pic_fit(s15, panels["fig15_param"], 8.86, 1.95, 4.10, 3.20)
    add_text(s15, 9.06, 5.20, 3.90, 0.32, "(c)", size=14)

    # -----------------------------------------------------------------------
    # SLIDE 16: FIG 16 — SENSITIVITY & SPECIFICITY (% + FRACTION, 1x2)
    # -----------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_slide_tag(
        s16, "Fig. 16 — Multimodal Fusion Sensitivity & Specificity (1×2 Editable Layout)",
        "Fig. 16. Sensitivity and specificity (percentage and exact fraction) across multimodal fusion models at "
        "OOF-locked Youden thresholds on (a) 77-patient 5-fold OOF CV (113 active, 760 inactive) and "
        "(b) 11-patient held-out test set (21 active, 98 inactive)."
    )
    add_pic_fit(s16, panels["fig16_legend"], 4.6, 0.72, 4.1, 0.42)
    add_pic_fit(s16, panels["fig16_oof"], 0.55, 1.45, 6.00, 4.25)
    add_text(s16, 1.15, 5.76, 5.20, 0.34, "(a)", size=14)
    add_pic_fit(s16, panels["fig16_test"], 6.78, 1.45, 6.00, 4.25)
    add_text(s16, 7.38, 5.76, 5.20, 0.34, "(b)", size=14)

    prs.save(PPTX_PATH)
    print(f"SAVED EDITABLE PPTX -> {PPTX_PATH}")
    print(f"SAVED COMPOSITES    -> {COMP_DIR}")
    print(f"SAVED PANELS        -> {PANEL_DIR}")


def main():
    panels = generate_all_figures()
    build_editable_pptx(panels)


if __name__ == "__main__":
    main()
