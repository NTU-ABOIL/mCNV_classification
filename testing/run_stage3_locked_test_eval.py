#!/usr/bin/env python3
"""
One-Shot Held-Out Test Set Evaluation (Stage 3 Locked Models).

Strictly leakage-free protocol:
  1. Loads locked checkpoints (5 folds x 3 seeds = 15 checkpoints per modality, 45 total)
     and verifies each checkpoint's stored temperature T*, fold, and modality against summary.json.
  2. Runs deterministic eval() inference on the untouched held-out test set
     (119 exams / 11 patients from master_manifest_paired_5fold.csv, split_set == 'test').
  3. Aggregates per-modality calibrated logits:
       - ens_3seed     : mean of calibrated logits across all 15 checkpoints (3 seeds x 5 folds)
       - single_seed42 : mean of calibrated logits across 5 folds of seed=42
  4. Applies the ALREADY-FITTED, FROZEN meta-learner pipelines (.pkl trained only on OOF):
       - MetaLR_3Mod_Calib_model.pkl
       - MetaLR_OCT0_OCT1_model.pkl
       - plus zero-parameter EqAvg_3Mod and single-modality baselines (OCT0, OCT1, OCTA3).
  5. Locks all clinical decision thresholds strictly on OOF (train_valid, N=873) before
     evaluating on test (0.50, OOF Youden-J, OOF max-F1, OOF Sens>=0.90 rule-out).
  6. Computes patient-level cluster bootstrap 95% CIs (B=5000, resampling 11 test patients)
     and paired deltas, plus publication-ready 300 DPI figures.

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/final_test_evaluation_stage3/
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit as sigmoid

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
)

PROJECT_ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training"))
from Swin_model_factory import create_model

MANIFEST_PATH = os.path.join(
    PROJECT_ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv"
)
CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints", "swin_tiny")
TRAIN_ROOT = os.path.join(PROJECT_ROOT, "outputs", "training", "swin_tiny")
META_ROOT = os.path.join(PROJECT_ROOT, "outputs", "meta_stacking_stage3")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "final_test_evaluation_stage3")

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
N_BOOT = 5000
BOOT_SEED = 42

LOCKED_RUNS = {
    "OCT0": {
        42:   "NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3_1221_201131_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100",
        100:  "NoWS_S3_OCT0_Final_LR1.2e-3_Seed100_1222_223434_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_S100_EP100",
        2026: "NoWS_S3_OCT0_Final_LR1.2e-3_Seed2026_1222_225824_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_S2026_EP100",
    },
    "OCT1": {
        42:   "NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4_1221_211933_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100",
        100:  "NoWS_S3_OCT1_Final_LR8e-4_Seed100_1222_231511_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_S100_EP100",
        2026: "NoWS_S3_OCT1_Final_LR8e-4_Seed2026_1222_233603_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_S2026_EP100",
    },
    "OCTA3": {
        42:   "OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5_1222_202754_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_EP100",
        100:  "NoWS_S3_OCTA3_Final_LR5e-4_WU5_Seed100_1222_235502_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_S100_EP100",
        2026: "NoWS_S3_OCTA3_Final_LR5e-4_WU5_Seed2026_1223_000807_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_S2026_EP100",
    },
}

PATH_COL = {"OCT0": "oct0_image_path", "OCT1": "oct1_image_path", "OCTA3": "octa3_image_path"}


class TestImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = list(image_paths)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        nb = int(mask.sum())
        if nb > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (nb / n) * abs(acc - conf)
            bins.append({"lower": float(lo), "upper": float(hi), "n": nb, "acc": acc, "conf": conf})
        else:
            bins.append({"lower": float(lo), "upper": float(hi), "n": 0, "acc": None, "conf": None})
    return float(ece), bins


def eval_continuous_metrics(y: np.ndarray, p: np.ndarray) -> tuple:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    ece, _ = compute_ece(y, pc, 10)
    return (
        float(roc_auc_score(y, pc)),
        float(average_precision_score(y, pc)),
        float(log_loss(y, pc)),
        float(brier_score_loss(y, pc)),
        ece,
    )


def eval_threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yp = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {
        "threshold": float(thr),
        "balanced_acc": float(balanced_accuracy_score(y, yp)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1_active": float(f1_score(y, yp, pos_label=1, average="binary", zero_division=0)),
        "f1_macro": float(f1_score(y, yp, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, yp)),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def derive_oof_thresholds(
    y_oof: np.ndarray,
    p_oof: np.ndarray,
    oof_draws: list,
    target_lb: float = 0.92,
    pct: float = 2.5,
) -> tuple:
    fpr, tpr, roc_thr = roc_curve(y_oof, p_oof)
    j_idx = int(np.argmax(tpr - fpr))
    thr_youden = float(roc_thr[j_idx])

    prec, rec, pr_thr = precision_recall_curve(y_oof, p_oof)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    thr_f1 = float(pr_thr[int(np.argmax(f1s))])

    # Highest specificity (lowest FPR) with point Sensitivity >= 0.90 on OOF
    ok = np.where(tpr >= 0.90)[0]
    best_idx = ok[int(np.argmin(fpr[ok]))] if len(ok) > 0 else j_idx
    thr_sens90 = float(roc_thr[best_idx])

    # Patient-cluster bootstrap lower-bound rule:
    # Highest threshold where two-sided 95% CI lower bound (p2.5) of OOF sensitivity >= target_lb
    pos_p = np.sort(np.unique(p_oof[y_oof == 1]))
    grid = np.unique(np.concatenate([pos_p, np.linspace(0.005, 0.30, 591)]))
    boot_pos_probs = [np.sort(p_oof[idx][y_oof[idx] == 1]) for idx in oof_draws]
    boot_pos_counts = np.array([len(a) for a in boot_pos_probs], dtype=np.float64)
    n_b = len(oof_draws)

    def sens_lb(thr_val: float) -> float:
        s = np.empty(n_b, dtype=np.float64)
        for b in range(n_b):
            arr = boot_pos_probs[b]
            k = len(arr) - np.searchsorted(arr, thr_val, side="left")
            s[b] = k / boot_pos_counts[b]
        return float(np.percentile(s, pct))

    lo, hi, best = 0, len(grid) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if sens_lb(float(grid[mid])) >= target_lb:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    thr_boot95 = float(grid[best])
    boot95_meta = {
        "threshold": thr_boot95,
        "oof_sens_point": float((p_oof[y_oof == 1] >= thr_boot95).mean()),
        "oof_spec_point": float((p_oof[y_oof == 0] < thr_boot95).mean()),
        "oof_sens_ci_lo": float(sens_lb(thr_boot95)),
        "target_lb": float(target_lb),
        "percentile": float(pct),
    }

    thrs = {
        "fixed_0.50": 0.50,
        "oof_max_f1": thr_f1,
        "oof_youden": thr_youden,
        "oof_sens90": thr_sens90,
        "oof_boot95_sens92": thr_boot95,
    }
    return thrs, boot95_meta


def precompute_patient_draws(df: pd.DataFrame, n_boot: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    y = df["y_true"].to_numpy(dtype=int)
    pats = df["patient_id"].to_numpy()
    uniq_p = np.unique(pats)
    p2i = [np.flatnonzero(pats == pid) for pid in uniq_p]
    n_p = len(uniq_p)
    draws = []
    while len(draws) < n_boot:
        sp = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([p2i[k] for k in sp])
        if y[idx].min() != y[idx].max():
            draws.append(idx)
    return draws


def run_threshold_cluster_bootstrap(
    test_df: pd.DataFrame,
    model_thrs: dict,
    test_draws: list,
) -> pd.DataFrame:
    """Patient-level cluster bootstrap 95% CIs for thresholded clinical metrics on test."""
    y_all = test_df["y_true"].to_numpy(dtype=int)
    n_b = len(test_draws)
    metric_keys = ["sensitivity", "specificity", "ppv", "npv", "f1_active", "balanced_acc", "accuracy"]
    rows = []
    for m, thrs in model_thrs.items():
        p_all = test_df[f"prob_{m}"].to_numpy(dtype=np.float64)
        for tname in ["fixed_0.50", "oof_youden", "oof_boot95_sens92"]:
            tval = thrs[tname]
            pt = eval_threshold_metrics(y_all, p_all, tval)
            buf = np.empty((n_b, len(metric_keys)), dtype=np.float64)
            for b, idx in enumerate(test_draws):
                bm = eval_threshold_metrics(y_all[idx], p_all[idx], tval)
                buf[b] = [bm[k] for k in metric_keys]
            row = {
                "model": m, "threshold_rule": tname, "threshold": float(tval),
                "TP": pt["TP"], "FP": pt["FP"], "FN": pt["FN"], "TN": pt["TN"],
            }
            for j, k in enumerate(metric_keys):
                lo, hi = np.percentile(buf[:, j], [2.5, 97.5])
                row[k] = pt[k]
                row[f"{k}_ci_lo"] = float(lo)
                row[f"{k}_ci_hi"] = float(hi)
            rows.append(row)
    return pd.DataFrame(rows)


def run_test_cluster_bootstrap(df: pd.DataFrame, model_cols: list, pairs: list, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    y_all = df["y_true"].to_numpy(dtype=int)
    prob_mat = {m: df[f"prob_{m}"].to_numpy(dtype=np.float64) for m in model_cols}
    pat_ids = df["patient_id"].unique()
    pat_to_idx = [np.flatnonzero(df["patient_id"].to_numpy() == pid) for pid in pat_ids]
    n_pats = len(pat_ids)

    metric_names = ["auroc", "auprc", "bce", "brier", "ece"]
    point_est = {m: dict(zip(metric_names, eval_continuous_metrics(y_all, prob_mat[m]))) for m in model_cols}
    boot_vals = {m: np.empty((n_boot, len(metric_names)), dtype=np.float64) for m in model_cols}

    b = 0
    skipped = 0
    while b < n_boot:
        sampled = rng.integers(0, n_pats, size=n_pats)
        idx = np.concatenate([pat_to_idx[p] for p in sampled])
        yb = y_all[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        for m in model_cols:
            boot_vals[m][b] = eval_continuous_metrics(yb, prob_mat[m][idx])
        b += 1

    model_rows = []
    for m in model_cols:
        row = {"model": m}
        for j, mn in enumerate(metric_names):
            arr = boot_vals[m][:, j]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            row[mn] = point_est[m][mn]
            row[f"{mn}_ci_lo"] = float(lo)
            row[f"{mn}_ci_hi"] = float(hi)
            row[f"{mn}_boot_sd"] = float(arr.std(ddof=1))
        model_rows.append(row)

    delta_rows = []
    for ma, mb in pairs:
        if ma not in boot_vals or mb not in boot_vals:
            continue
        for j, mn in enumerate(metric_names):
            pt_d = point_est[ma][mn] - point_est[mb][mn]
            d_arr = boot_vals[ma][:, j] - boot_vals[mb][:, j]
            lo, hi = np.percentile(d_arr, [2.5, 97.5])
            p_two = float(min(1.0, 2.0 * min(np.mean(d_arr <= 0.0), np.mean(d_arr >= 0.0))))
            delta_rows.append({
                "comparison": f"{ma} - {mb}",
                "metric": mn,
                "delta": float(pt_d),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "p_two_sided": p_two,
                "ci_excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            })

    return pd.DataFrame(model_rows), pd.DataFrame(delta_rows), skipped


def make_figures(
    test_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    thr_dict: dict,
    all_model_thrs: dict,
    out_dir: str,
    title_prefix: str,
):
    y = test_df["y_true"].to_numpy(dtype=int)
    ci_map = ci_df.set_index("model").to_dict(orient="index")

    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    plot_specs = [
        ("MetaLR_3Mod_Calib", "3-Mod Meta-LR (Calib)", "#1D4ED8", 2.6, "-"),
        ("MetaLR_OCT0_OCT1",  "2-Mod Meta-LR (OCT0+OCT1)", "#0F766E", 1.8, "--"),
        ("OCT0",              "OCT0 (3-seed)", "#EA580C", 1.8, "-"),
        ("OCT1",              "OCT1 (3-seed)", "#7C3AED", 1.6, "-."),
        ("OCTA3",             "OCTA3 (3-seed)", "#64748B", 1.6, ":"),
    ]

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    for key, label, col, lw, ls in plot_specs:
        p = test_df[f"prob_{key}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        c = ci_map[key]
        ax.plot(
            fpr, tpr, color=col, lw=lw, linestyle=ls,
            label=f"{label}: {c['auroc']:.3f} [{c['auroc_ci_lo']:.3f}–{c['auroc_ci_hi']:.3f}]"
        )
    ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=1.0, ls="--", label="Chance")
    ax.set_xlabel("1 − Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title(f"{title_prefix} — Held-Out Test ROC (N=119 exams, 11 pts)")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curves_comparison.png"), dpi=300)
    plt.close()

    # 2. PR Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    prev = float(y.mean())
    for key, label, col, lw, ls in plot_specs:
        p = test_df[f"prob_{key}"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        c = ci_map[key]
        ax.plot(
            rec, prec, color=col, lw=lw, linestyle=ls,
            label=f"{label}: {c['auprc']:.3f} [{c['auprc_ci_lo']:.3f}–{c['auprc_ci_hi']:.3f}]"
        )
    ax.axhline(prev, color="#DC2626", lw=1.0, ls=":", label=f"Prevalence = {prev:.3f}")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title(f"{title_prefix} — Held-Out Test PR Curve (N=119 exams, 11 pts)")
    ax.legend(loc="lower left", fontsize=9.2, frameon=True)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curves_comparison.png"), dpi=300)
    plt.close()

    # 3. Reliability diagram for MetaLR_3Mod_Calib
    p_meta = test_df["prob_MetaLR_3Mod_Calib"].to_numpy()
    ece, bins = compute_ece(y, p_meta, 10)
    brier = brier_score_loss(y, p_meta)
    xs = [b["conf"] for b in bins if b["n"] > 0]
    ys = [b["acc"] for b in bins if b["n"] > 0]
    ns = [b["n"] for b in bins if b["n"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], color="#6B7280", ls="--", lw=1.0, label="Perfect calibration")
    ax.plot(xs, ys, color="#1D4ED8", lw=1.8)
    ax.scatter(xs, ys, s=[n * 6 + 35 for n in ns], color="#1D4ED8", alpha=0.85, zorder=4,
               label=f"3-Mod Meta-LR (ECE={ece:.4f}, Brier={brier:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Active Fraction")
    ax.set_title(f"{title_prefix} — Test Reliability Diagram")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reliability_diagram_meta3mod.png"), dpi=300)
    plt.close()

    # 4. Confusion matrices for MetaLR_3Mod_Calib at 3 OOF-locked thresholds
    chosen = [
        ("fixed_0.50", "Threshold = 0.50"),
        ("oof_youden", "OOF Youden-J"),
        ("oof_boot95_sens92", "OOF Boot95 LB Sens≥92%"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    for ax, (tk, label) in zip(axes, chosen):
        thr = thr_dict[tk]
        yp = (p_meta >= thr).astype(int)
        cm = confusion_matrix(y, yp, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c_i in range(2):
                val = cm[r, c_i]
                ax.text(c_i, r, str(val), ha="center", va="center", fontsize=15, fontweight="bold",
                        color="white" if val > cm.max() * 0.5 else "black")
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Inactive", "Active"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Inactive", "Active"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{label} (thr={thr:.3f})\nSens={sens:.3f}, Spec={spec:.3f}, NPV={npv:.3f}", fontsize=10.0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices_meta3mod.png"), dpi=300)
    plt.close()

    # 5. Confusion matrices across ALL modalities at OOF Boot95 LB Sens>=92%
    all_specs = [
        ("OCT0", "OCT0"),
        ("OCT1", "OCT1"),
        ("OCTA3", "OCTA3"),
        ("MetaLR_OCT0_OCT1", "Meta-LR (OCT0+OCT1)"),
        ("MetaLR_3Mod_Calib", "Meta-LR (3-Mod)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(21.5, 4.2))
    for ax, (mk, mlabel) in zip(axes, all_specs):
        thr = all_model_thrs[mk]["oof_boot95_sens92"]
        yp = (test_df[f"prob_{mk}"].to_numpy() >= thr).astype(int)
        cm = confusion_matrix(y, yp, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c_i in range(2):
                val = cm[r, c_i]
                ax.text(c_i, r, str(val), ha="center", va="center", fontsize=14, fontweight="bold",
                        color="white" if val > cm.max() * 0.5 else "black")
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Inactive", "Active"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Inactive", "Active"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True" if mk == "OCT0" else "")
        ax.set_title(f"{mlabel} (thr={thr:.3f})\nSens={sens:.3f}, Spec={spec:.3f}, NPV={npv:.3f}", fontsize=9.8)
    fig.suptitle(f"{title_prefix} — Held-Out Test Confusion Matrices (OOF 95%-LB Sens ≥ 92% Rule)", y=1.02, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices_all_models_boot95_sens92.png"), dpi=300, bbox_inches="tight")
    plt.close()


@torch.no_grad()
def infer_all_checkpoints(test_df: pd.DataFrame, device) -> dict:
    tf_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    results = {}  # results[(mod, seed, fold)] = dict(raw_logits, calib_logits, T)
    t_start = time.time()

    for mod in ["OCT0", "OCT1", "OCTA3"]:
        ds = TestImageDataset(test_df[PATH_COL[mod]].tolist(), tf_val)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

        # Reuse one Swin-Tiny skeleton per modality for speed
        model = create_model("swin_tiny", num_classes=1, pretrained=False, drop_rate=0.2, drop_path_rate=0.0).to(device)
        model.eval()

        for seed in [42, 100, 2026]:
            tag = LOCKED_RUNS[mod][seed]
            summ = json.load(open(os.path.join(TRAIN_ROOT, mod, tag, "summary.json")))
            t_map = {int(fr["fold"]): float(fr["temperature"]) for fr in summ["fold_results"]}

            for fold in range(1, 6):
                ckpt_path = os.path.join(CKPT_ROOT, mod, tag, "Kfold", f"fold{fold}", "model_best.pth")
                ck = torch.load(ckpt_path, map_location=device, weights_only=False)
                assert ck["modality"] == mod, f"Modality mismatch in {ckpt_path}"
                assert int(ck["fold"]) == fold, f"Fold mismatch in {ckpt_path}"
                T_ck = float(ck["temperature"])
                assert np.isclose(T_ck, t_map[fold], atol=1e-5), f"T* mismatch ckpt={T_ck} vs summary={t_map[fold]}"

                model.load_state_dict(ck["model_state_dict"])
                model.eval()

                logits_list = []
                for xb in loader:
                    xb = xb.to(device, non_blocking=True)
                    out = model(xb).view(-1).detach().cpu().numpy().astype(np.float64)
                    logits_list.append(out)
                raw_logits = np.concatenate(logits_list, axis=0)
                calib_logits = raw_logits / T_ck
                results[(mod, seed, fold)] = {
                    "raw_logits": raw_logits,
                    "calib_logits": calib_logits,
                    "T": T_ck,
                }
            print(f"[{time.time()-t_start:5.1f}s] Inferred {mod:5s} seed={seed:4d} (5 folds, T*={[round(t_map[f],3) for f in range(1,6)]})")

    return results


def evaluate_mode(mode_name: str, seeds: list, test_df: pd.DataFrame, ckpt_results: dict):
    out_dir = os.path.join(OUT_ROOT, mode_name)
    os.makedirs(out_dir, exist_ok=True)
    meta_dir = os.path.join(META_ROOT, mode_name)

    # Load frozen meta-learner pipelines trained strictly on OOF
    pipe_3mod = joblib.load(os.path.join(meta_dir, "MetaLR_3Mod_Calib_model.pkl"))
    pipe_2mod = joblib.load(os.path.join(meta_dir, "MetaLR_OCT0_OCT1_model.pkl"))
    pipe_bal  = joblib.load(os.path.join(meta_dir, "MetaLR_3Mod_Balanced_model.pkl"))

    # Derive frozen operating thresholds strictly from OOF predictions
    oof_df = pd.read_csv(os.path.join(meta_dir, "all_models_oof_predictions.csv"))
    y_oof = oof_df["y_true"].to_numpy(dtype=int)

    # Aggregate calibrated logits per modality across seeds x 5 folds
    mod_logits = {}
    for mod in ["OCT0", "OCT1", "OCTA3"]:
        stack = [ckpt_results[(mod, s, f)]["calib_logits"] for s in seeds for f in range(1, 6)]
        mod_logits[mod] = np.mean(stack, axis=0)

    out_preds = test_df[["exam_key", "patient_id", "eye", "exam_date", "y_true"]].copy()
    out_preds["logit_OCT0"] = mod_logits["OCT0"]
    out_preds["logit_OCT1"] = mod_logits["OCT1"]
    out_preds["logit_OCTA3"] = mod_logits["OCTA3"]

    out_preds["prob_OCT0"] = sigmoid(mod_logits["OCT0"])
    out_preds["prob_OCT1"] = sigmoid(mod_logits["OCT1"])
    out_preds["prob_OCTA3"] = sigmoid(mod_logits["OCTA3"])
    out_preds["prob_EqAvg_3Mod"] = sigmoid(
        (mod_logits["OCT0"] + mod_logits["OCT1"] + mod_logits["OCTA3"]) / 3.0
    )

    X_3mod = np.column_stack([mod_logits["OCT0"], mod_logits["OCT1"], mod_logits["OCTA3"]])
    X_2mod = np.column_stack([mod_logits["OCT0"], mod_logits["OCT1"]])

    out_preds["prob_MetaLR_3Mod_Calib"] = pipe_3mod.predict_proba(X_3mod)[:, 1]
    out_preds["prob_MetaLR_OCT0_OCT1"] = pipe_2mod.predict_proba(X_2mod)[:, 1]
    out_preds["prob_MetaLR_3Mod_Balanced"] = pipe_bal.predict_proba(X_3mod)[:, 1]

    out_preds.to_csv(os.path.join(out_dir, "heldout_test_predictions.csv"), index=False)

    model_cols = [
        "OCT0", "OCT1", "OCTA3", "EqAvg_3Mod",
        "MetaLR_OCT0_OCT1", "MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced"
    ]
    pairs = [
        ("MetaLR_3Mod_Calib", "OCT0"),
        ("MetaLR_3Mod_Calib", "OCT1"),
        ("MetaLR_3Mod_Calib", "OCTA3"),
        ("MetaLR_3Mod_Calib", "MetaLR_OCT0_OCT1"),
        ("MetaLR_3Mod_Calib", "EqAvg_3Mod"),
        ("MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced"),
        ("OCT0", "OCT1"),
        ("OCT0", "OCTA3"),
        ("OCT1", "OCTA3"),
    ]

    ci_df, delta_df, skipped = run_test_cluster_bootstrap(out_preds, model_cols, pairs, N_BOOT, BOOT_SEED)
    ci_df.to_csv(os.path.join(out_dir, "test_cluster_bootstrap_ci.csv"), index=False)
    delta_df.to_csv(os.path.join(out_dir, "test_cluster_bootstrap_deltas.csv"), index=False)

    # Thresholded clinical metrics using OOF-locked thresholds (including Patient-Bootstrap 95%-LB Sens>=92%)
    y_test = out_preds["y_true"].to_numpy(dtype=int)
    oof_draws = precompute_patient_draws(oof_df, N_BOOT, BOOT_SEED)
    test_draws = precompute_patient_draws(out_preds, N_BOOT, BOOT_SEED)

    thr_rows = []
    meta_thrs = {}
    all_model_thrs = {}
    boot95_oof_info = {}
    for m in ["OCT0", "OCT1", "OCTA3", "EqAvg_3Mod", "MetaLR_OCT0_OCT1", "MetaLR_3Mod_Calib"]:
        thrs, b95_meta = derive_oof_thresholds(y_oof, oof_df[f"prob_{m}"].to_numpy(), oof_draws, target_lb=0.92, pct=2.5)
        all_model_thrs[m] = thrs
        boot95_oof_info[m] = b95_meta
        if m == "MetaLR_3Mod_Calib":
            meta_thrs = thrs
        for tname, tval in thrs.items():
            tm = eval_threshold_metrics(y_test, out_preds[f"prob_{m}"].to_numpy(), tval)
            oof_tm = eval_threshold_metrics(y_oof, oof_df[f"prob_{m}"].to_numpy(), tval)
            thr_rows.append({
                "model": m,
                "threshold_rule": tname,
                "oof_sens": oof_tm["sensitivity"],
                "oof_spec": oof_tm["specificity"],
                **tm,
            })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(os.path.join(out_dir, "test_threshold_metrics_oof_locked.csv"), index=False)

    thr_ci_df = run_threshold_cluster_bootstrap(out_preds, all_model_thrs, test_draws)
    thr_ci_df.to_csv(os.path.join(out_dir, "test_cluster_bootstrap_threshold_ci.csv"), index=False)

    # Figures (for primary ens_3seed and single_seed42)
    make_figures(out_preds, ci_df, meta_thrs, all_model_thrs, out_dir, f"Swin-Tiny ({mode_name})")

    # Save summary JSON
    pat_counts = out_preds.groupby("patient_id")["y_true"].agg(["count", "sum"])
    summary = {
        "mode": mode_name,
        "seeds": seeds,
        "n_checkpoints_per_modality": len(seeds) * 5,
        "test_n_exams": int(len(out_preds)),
        "test_n_patients": int(out_preds["patient_id"].nunique()),
        "test_n_active": int(y_test.sum()),
        "test_active_rate": float(y_test.mean()),
        "test_exams_per_patient_mean": float(pat_counts["count"].mean()),
        "test_exams_per_patient_median": float(pat_counts["count"].median()),
        "test_exams_per_patient_min": int(pat_counts["count"].min()),
        "test_exams_per_patient_max": int(pat_counts["count"].max()),
        "bootstrap_B": N_BOOT,
        "bootstrap_skipped_degenerate": skipped,
        "oof_locked_thresholds_meta3mod": meta_thrs,
        "oof_boot95_sens92_details": boot95_oof_info,
    }
    with open(os.path.join(out_dir, "test_evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n==================== HELD-OUT TEST: {mode_name} (N=119 exams, 11 pts, skipped={skipped}) ====================")
    for _, r in ci_df.iterrows():
        print(
            f"  {r['model']:22s} | "
            f"AUROC={r['auroc']:.4f} [{r['auroc_ci_lo']:.4f}, {r['auroc_ci_hi']:.4f}] | "
            f"AUPRC={r['auprc']:.4f} [{r['auprc_ci_lo']:.4f}, {r['auprc_ci_hi']:.4f}] | "
            f"BCE={r['bce']:.4f} [{r['bce_ci_lo']:.4f}, {r['bce_ci_hi']:.4f}] | "
            f"Brier={r['brier']:.4f} | ECE={r['ece']:.4f}"
        )
    print(f"\n--- {mode_name}: OOF-Locked Threshold Metrics for MetaLR_3Mod_Calib ---")
    sub_t = thr_df[thr_df["model"] == "MetaLR_3Mod_Calib"]
    print(sub_t[["threshold_rule", "threshold", "oof_sens", "oof_spec", "sensitivity", "specificity", "ppv", "npv", "f1_active", "balanced_acc", "TP", "FP", "FN", "TN"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n--- {mode_name}: ALL MODELS at OOF 95%-LB Sens>=92% Rule ---")
    sub_b = thr_df[thr_df["threshold_rule"] == "oof_boot95_sens92"]
    print(sub_b[["model", "threshold", "oof_sens", "oof_spec", "sensitivity", "specificity", "ppv", "npv", "f1_active", "balanced_acc", "TP", "FP", "FN", "TN"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n--- {mode_name}: Test Patient-Cluster 95% CIs at OOF 95%-LB Sens>=92% ---")
    sub_ci = thr_ci_df[thr_ci_df["threshold_rule"] == "oof_boot95_sens92"]
    for _, r in sub_ci.iterrows():
        print(
            f"  {r['model']:18s} (thr={r['threshold']:.4f}) | "
            f"Sens={r['sensitivity']:.3f} [{r['sensitivity_ci_lo']:.3f},{r['sensitivity_ci_hi']:.3f}] | "
            f"Spec={r['specificity']:.3f} [{r['specificity_ci_lo']:.3f},{r['specificity_ci_hi']:.3f}] | "
            f"NPV={r['npv']:.3f} [{r['npv_ci_lo']:.3f},{r['npv_ci_hi']:.3f}] | "
            f"TP={int(r['TP']):2d} FP={int(r['FP']):2d} FN={int(r['FN']):2d} TN={int(r['TN']):2d}"
        )

    print(f"\n--- {mode_name}: Key Paired Test Deltas (AUROC, AUPRC, BCE) ---")
    sub_d = delta_df[delta_df["metric"].isin(["auroc", "auprc", "bce"])]
    for _, r in sub_d.iterrows():
        star = " *" if r["ci_excludes_zero"] else ""
        print(f"  {r['comparison']:42s} | {r['metric']:5s} delta={r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p={r['p_two_sided']:.4f}{star}")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    manifest = pd.read_csv(MANIFEST_PATH)
    test_df = manifest[manifest["split_set"] == "test"].sort_values("exam_key").reset_index(drop=True)
    assert len(test_df) == 119, f"Expected 119 test exams, got {len(test_df)}"
    # Verify zero patient overlap with train_valid
    tv_pats = set(manifest[manifest["split_set"] == "train_valid"]["patient_id"])
    te_pats = set(test_df["patient_id"])
    assert len(tv_pats & te_pats) == 0, "LEAKAGE: patient overlap between train_valid and test!"
    print(f"Verified test set: {len(test_df)} exams, {len(te_pats)} patients, {int(test_df['y_true'].sum())} active ({test_df['y_true'].mean()*100:.1f}%), 0 patient overlap with train_valid.")

    ckpt_results = infer_all_checkpoints(test_df, device)

    # Save per-checkpoint test logits for full provenance
    per_ck_df = test_df[["exam_key", "patient_id", "y_true"]].copy()
    for (mod, seed, fold), d in sorted(ckpt_results.items()):
        per_ck_df[f"{mod}_S{seed}_F{fold}_raw"] = d["raw_logits"]
        per_ck_df[f"{mod}_S{seed}_F{fold}_cal"] = d["calib_logits"]
    per_ck_df.to_csv(os.path.join(OUT_ROOT, "per_checkpoint_test_logits.csv"), index=False)

    evaluate_mode("ens_3seed", [42, 100, 2026], test_df, ckpt_results)
    evaluate_mode("single_seed42", [42], test_df, ckpt_results)
    print("\n=== HELD-OUT TEST EVALUATION COMPLETE ===")


if __name__ == "__main__":
    main()
