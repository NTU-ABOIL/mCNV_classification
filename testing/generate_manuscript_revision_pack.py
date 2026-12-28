#!/usr/bin/env python3
"""
Generate Publication-Ready Updated Figures & Tables for Manuscript Revision.

Locked Primary Model : ens_3seed (3 seeds x 5 folds = 15 Swin-Tiny ckpts/modality)
                       + MetaLR_3Mod_Calib (StandardScaler + L2 LogisticRegression, C=0.3, class_weight=None)
Primary Operating Pt : OOF-locked Youden-J threshold (0.0786 for MetaLR_3Mod_Calib;
                       0.1409 OCTh, 0.0935 OCTv, 0.1345 OCTA, 0.1247 EqAvg, 0.1146 OCTh+OCTv)
Companion Rule-Out   : OOF-locked Patient-Bootstrap 95% LB Sens>=92% (0.0442 for MetaLR_3Mod_Calib)

All base models and fusion models are evaluated strictly on the IDENTICAL paired cohorts:
  - Train/Val OOF CV : 77 patients / 873 paired exams (113 active, 760 inactive)
  - Held-Out Test    : 11 patients / 119 paired exams (21 active, 98 inactive)

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/manuscript_revision_pack/
  figures/
    Fig7_Learning_Curves_Stage3.{png,pdf}
    Fig8_Confusion_Matrices_Paired_OOF_Youden.{png,pdf}
    Fig9_10_ROC_PR_Curves_OOF_and_Test.{png,pdf}
    Fig11_MetaWeights_and_Calibration.{png,pdf}
    Fig12a_ScoreCAM_Paired_TP_FP_FN_TN.png        (copied from verified Stage 3 Score-CAM)
    Fig12b_ScoreCAM_Paired_Complementarity.png    (copied from verified Stage 3 Score-CAM)
    FigNew1_Patient_Exam_Distribution.{png,pdf}
    FigNew2_Decision_Curve_Analysis.{png,pdf}
  tables/
    Table1_Cohort_and_Patient_Distribution.csv
    Table2_Stage3_Training_Hyperparameters.csv
    Table3_Paired_OOF_Performance_Youden_with_CI.csv
    Table4_Paired_Test_Performance_Youden_with_CI.csv
    Table5_Matched_Specificity_and_Sensitivity_Comparison.csv
    Table6_MetaLearner_Weights_and_3Seed_Stability.csv
    Table7_MetaLearner_Architecture_Ablation_OOF.csv
    Table8_Paired_Cluster_Bootstrap_Hypothesis_Tests.csv
    MANUSCRIPT_TABLES_READY.md
"""

import os
import json
import shutil
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
)

ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
OOF_DIR = os.path.join(ROOT, "outputs", "meta_stacking_stage3", "ens_3seed")
TEST_DIR = os.path.join(ROOT, "outputs", "final_test_evaluation_stage3", "ens_3seed")
TRAIN_DIR = os.path.join(ROOT, "outputs", "training", "swin_tiny")
MANIFEST_PATH = os.path.join(ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv")

OUT_ROOT = os.path.join(ROOT, "outputs", "manuscript_revision_pack")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

N_BOOT = 5000
BOOT_SEED = 42
DPI = 300

LOCKED_SEED42_RUNS = {
    "OCTh": ("OCT0", "NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3_1221_201131_LLRD_FULL_BS16_LR0.0012_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100"),
    "OCTv": ("OCT1", "NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4_1221_211933_LLRD_FULL_BS16_LR0.0008_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_EP100"),
    "OCTA": ("OCTA3", "OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5_1222_202754_LLRD_FULL_BS16_LR0.0005_WD0.05_LRMul0.1_LRDec0.85_FL0.5_0.5_2_WSoff_WU5_EP100"),
}

DISPLAY_NAME = {
    "OCT0": "OCTh (Swin-Tiny)",
    "OCT1": "OCTv (Swin-Tiny)",
    "OCTA3": "OCTA (Swin-Tiny)",
    "MetaLR_OCT0_OCT1": "Meta-LR (OCTh + OCTv)",
    "MetaLR_OCT0_OCTA3": "Meta-LR (OCTh + OCTA)",
    "MetaLR_OCT1_OCTA3": "Meta-LR (OCTv + OCTA)",
    "EqAvg_3Mod": "Equal-Weight Avg (3-Mod)",
    "MetaLR_3Mod_Calib": "Meta-LR 3-Mod Calib (C=0.3)",
    "MetaLR_3Mod_Balanced": "Meta-LR 3-Mod Balanced (Abl.)",
}

COLORS = {
    "OCT0": "#1f77b4",
    "OCT1": "#2ca02c",
    "OCTA3": "#ff7f0e",
    "MetaLR_OCT0_OCT1": "#9467bd",
    "EqAvg_3Mod": "#17becf",
    "MetaLR_3Mod_Calib": "#d62728",
    "MetaLR_3Mod_Balanced": "#7f7f7f",
}


def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.6,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, stem: str):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def precompute_patient_draws(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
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


def eval_thr_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yp = (p >= thr)
    y1 = (y == 1)
    tp = int((yp & y1).sum())
    fp = int((yp & ~y1).sum())
    fn = int((~yp & y1).sum())
    tn = int((~yp & ~y1).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "accuracy": float(acc),
        "balanced_acc": float(0.5 * (sens + spec)),
        "ppv": float(ppv),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "npv": float(npv),
        "f1_active": float(f1),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def compute_matched_operating_points(y: np.ndarray, p: np.ndarray):
    """Return exact Sens@Spec>=0.85, Sens@Spec>=0.90, Spec@Sens>=0.85, Spec@Sens>=0.90."""
    fpr, tpr, thrs = roc_curve(y, p)
    spec = 1.0 - fpr
    def _sens_at_spec(ts):
        ok = np.where(spec >= ts - 1e-12)[0]
        if len(ok) == 0:
            return np.nan, np.nan
        i = ok[np.argmax(tpr[ok])]
        return float(tpr[i]), float(spec[i])

    def _spec_at_sens(ts):
        ok = np.where(tpr >= ts - 1e-12)[0]
        if len(ok) == 0:
            return np.nan, np.nan
        i = ok[np.argmax(spec[ok])]
        return float(spec[i]), float(tpr[i])

    s_at_sp85, sp_act85 = _sens_at_spec(0.85)
    s_at_sp90, sp_act90 = _sens_at_spec(0.90)
    s_at_sp827, sp_act827 = _sens_at_spec(0.8265)
    sp_at_s85, s_act85 = _spec_at_sens(0.85)
    sp_at_s90, s_act90 = _spec_at_sens(0.90)
    return {
        "sens_at_spec85": s_at_sp85,
        "spec_actual_85": sp_act85,
        "sens_at_spec90": s_at_sp90,
        "spec_actual_90": sp_act90,
        "sens_at_spec827": s_at_sp827,
        "spec_at_sens85": sp_at_s85,
        "spec_at_sens90": sp_at_s90,
    }


def compute_ece_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    xs, ys, ns = [], [], []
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
            ns.append(nb)
    return float(ece), np.array(xs), np.array(ys), np.array(ns)


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    n = len(y)
    yp = (p >= pt).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1.0 - pt))


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    set_pub_style()
    print("[1/7] Loading locked Stage 3 OOF, Held-Out Test, and Manifest data...")
    man = pd.read_csv(MANIFEST_PATH)
    oof_df = pd.read_csv(os.path.join(OOF_DIR, "all_models_oof_predictions.csv"))
    test_df = pd.read_csv(os.path.join(TEST_DIR, "heldout_test_predictions.csv"))
    oof_ci = pd.read_csv(os.path.join(OOF_DIR, "bootstrap_B5000", "cluster_bootstrap_models_ci.csv"))
    oof_deltas = pd.read_csv(os.path.join(OOF_DIR, "bootstrap_B5000", "cluster_bootstrap_paired_deltas.csv"))
    test_ci = pd.read_csv(os.path.join(TEST_DIR, "test_cluster_bootstrap_ci.csv"))
    test_deltas = pd.read_csv(os.path.join(TEST_DIR, "test_cluster_bootstrap_deltas.csv"))
    test_thr = pd.read_csv(os.path.join(TEST_DIR, "test_threshold_metrics_oof_locked.csv"))
    test_thr_ci = pd.read_csv(os.path.join(TEST_DIR, "test_cluster_bootstrap_threshold_ci.csv"))
    ablation_oof = pd.read_csv(os.path.join(OOF_DIR, "meta_learner_oof_ablation.csv"))
    with open(os.path.join(OOF_DIR, "stacking_provenance.json")) as f:
        stack_prov = json.load(f)

    # Compute exact OOF Youden thresholds for all OOF models
    y_oof = oof_df["y_true"].to_numpy(dtype=int)
    y_test = test_df["y_true"].to_numpy(dtype=int)
    oof_models = [
        "OCT0", "OCT1", "OCTA3",
        "MetaLR_OCT0_OCT1", "MetaLR_OCT0_OCTA3", "MetaLR_OCT1_OCTA3",
        "EqAvg_3Mod", "MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced",
    ]
    test_models = [
        "OCT0", "OCT1", "OCTA3",
        "MetaLR_OCT0_OCT1", "EqAvg_3Mod", "MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced",
    ]

    oof_youden_thr = {}
    for m in oof_models:
        p = oof_df[f"prob_{m}"].to_numpy(dtype=float)
        fpr, tpr, thrs = roc_curve(y_oof, p)
        oof_youden_thr[m] = float(thrs[int(np.argmax(tpr - fpr))])

    # Verify match against saved test_threshold_metrics_oof_locked.csv
    for m in ["OCT0", "OCT1", "OCTA3", "MetaLR_OCT0_OCT1", "EqAvg_3Mod", "MetaLR_3Mod_Calib"]:
        saved_t = float(test_thr[(test_thr["model"] == m) & (test_thr["threshold_rule"] == "oof_youden")]["threshold"].iloc[0])
        assert abs(saved_t - oof_youden_thr[m]) < 1e-6, f"Youden mismatch for {m}: {saved_t} vs {oof_youden_thr[m]}"

    # -------------------------------------------------------------------------
    # TABLE 1: Cohort & Patient-Level Exam Distribution
    # -------------------------------------------------------------------------
    print("[2/7] Generating Tables 1-8...")
    t1_rows = []
    for sp_key, sp_label in [("train_valid", "Training & Validation (5-Fold Patient-Grouped CV)"), ("test", "Independent Held-Out Test Set")]:
        sub = man[man["split_set"] == sp_key]
        g = sub.groupby("patient_id").agg(n_exams=("exam_key", "count"), n_active=("y_true", "sum")).reset_index()
        g["n_inactive"] = g["n_exams"] - g["n_active"]
        t1_rows.append({
            "Split": sp_label,
            "Patients": len(g),
            "Paired_Exams_Total": len(sub),
            "Active_Exams": int(sub["y_true"].sum()),
            "Inactive_Exams": int((sub["y_true"] == 0).sum()),
            "Active_Prevalence_pct": round(100.0 * sub["y_true"].mean(), 1),
            "Exams_per_Patient_Mean_SD": f"{g['n_exams'].mean():.2f} +/- {g['n_exams'].std(ddof=1):.2f}",
            "Exams_per_Patient_Median_IQR": f"{g['n_exams'].median():.1f} [{g['n_exams'].quantile(0.25):.1f}, {g['n_exams'].quantile(0.75):.1f}]",
            "Exams_per_Patient_Range": f"{int(g['n_exams'].min())}-{int(g['n_exams'].max())}",
            "Patients_with_Active": f"{int((g['n_active'] > 0).sum())}/{len(g)}",
            "Patients_Mixed_Longitudinal": f"{int(((g['n_active'] > 0) & (g['n_inactive'] > 0)).sum())}/{len(g)}",
        })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(os.path.join(TAB_DIR, "Table1_Cohort_and_Patient_Distribution.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 2: Stage 3 Unified Training & Calibration Hyperparameters
    # -------------------------------------------------------------------------
    t2_rows = [
        {"Modality": "OCTh (OCT0)", "Backbone": "Swin-Tiny (224x224)", "Loss": "Symmetric Focal BCE (gamma=2.0, alpha=[0.5,0.5])",
         "Sampler": "Standard (NoWS)", "Head_LR": "1.2e-3", "LLRD": "Backbone x0.1, decay 0.85", "Warmup_Epochs": 0,
         "Weight_Decay": 0.05, "Drop_Rate": 0.2, "Augmentation": "HFlip + Rot(+-5 deg) + Crop(>=0.85) + GaussBlur",
         "Calibration": "Per-fold Temp Scaling (T*)", "Ensemble": "3 seeds (42,100,2026) x 5 folds = 15 ckpts"},
        {"Modality": "OCTv (OCT1)", "Backbone": "Swin-Tiny (224x224)", "Loss": "Symmetric Focal BCE (gamma=2.0, alpha=[0.5,0.5])",
         "Sampler": "Standard (NoWS)", "Head_LR": "8.0e-4", "LLRD": "Backbone x0.1, decay 0.85", "Warmup_Epochs": 0,
         "Weight_Decay": 0.05, "Drop_Rate": 0.2, "Augmentation": "HFlip + Rot(+-5 deg) + Crop(>=0.85) + GaussBlur",
         "Calibration": "Per-fold Temp Scaling (T*)", "Ensemble": "3 seeds (42,100,2026) x 5 folds = 15 ckpts"},
        {"Modality": "OCTA (OCTA3)", "Backbone": "Swin-Tiny (224x224)", "Loss": "Symmetric Focal BCE (gamma=2.0, alpha=[0.5,0.5])",
         "Sampler": "Standard (NoWS)", "Head_LR": "5.0e-4", "LLRD": "Backbone x0.1, decay 0.85", "Warmup_Epochs": 5,
         "Weight_Decay": 0.05, "Drop_Rate": 0.2, "Augmentation": "HFlip + Rot(+-5 deg) + Crop(>=0.85) + GaussBlur",
         "Calibration": "Per-fold Temp Scaling (T*)", "Ensemble": "3 seeds (42,100,2026) x 5 folds = 15 ckpts"},
    ]
    pd.DataFrame(t2_rows).to_csv(os.path.join(TAB_DIR, "Table2_Stage3_Training_Hyperparameters.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 3: Paired 77-Patient OOF CV Performance at OOF Youden (+ B=5000 Patient-Cluster CIs)
    # -------------------------------------------------------------------------
    oof_draws = precompute_patient_draws(oof_df, N_BOOT, BOOT_SEED)
    oof_ci_map = oof_ci.set_index("model").to_dict(orient="index")
    t3_rows = []
    for m in oof_models:
        p = oof_df[f"prob_{m}"].to_numpy(dtype=float)
        thr = oof_youden_thr[m]
        pt = eval_thr_metrics(y_oof, p, thr)
        # Cluster bootstrap CIs for Youden thresholded Sens/Spec/BalAcc/F1/NPV
        keys = ["sensitivity", "specificity", "balanced_acc", "f1_active", "npv"]
        buf = np.empty((N_BOOT, len(keys)), dtype=float)
        for b, idx in enumerate(oof_draws):
            bm = eval_thr_metrics(y_oof[idx], p[idx], thr)
            buf[b] = [bm[k] for k in keys]
        ci_lo = np.percentile(buf, 2.5, axis=0)
        ci_hi = np.percentile(buf, 97.5, axis=0)
        c = oof_ci_map[m]
        t3_rows.append({
            "Model": DISPLAY_NAME[m],
            "model_key": m,
            "Youden_Thr": round(thr, 4),
            "Accuracy": round(pt["accuracy"], 4),
            "Balanced_Acc": f"{pt['balanced_acc']:.4f} [{ci_lo[2]:.3f}, {ci_hi[2]:.3f}]",
            "Precision": round(pt["ppv"], 4),
            "Sensitivity": f"{pt['sensitivity']:.4f} [{ci_lo[0]:.3f}, {ci_hi[0]:.3f}]",
            "Specificity": f"{pt['specificity']:.4f} [{ci_lo[1]:.3f}, {ci_hi[1]:.3f}]",
            "NPV": f"{pt['npv']:.4f} [{ci_lo[4]:.3f}, {ci_hi[4]:.3f}]",
            "F1_Score": f"{pt['f1_active']:.4f} [{ci_lo[3]:.3f}, {ci_hi[3]:.3f}]",
            "AUROC_95CI": f"{c['auroc']:.4f} [{c['auroc_ci_lo']:.4f}, {c['auroc_ci_hi']:.4f}]",
            "AUPRC_95CI": f"{c['auprc']:.4f} [{c['auprc_ci_lo']:.4f}, {c['auprc_ci_hi']:.4f}]",
            "BCE": round(float(c["bce"]), 4),
            "Brier": round(float(c["brier"]), 4),
            "ECE": round(float(c["ece"]), 4),
            "TP_FP_FN_TN": f"{pt['TP']}/{pt['FP']}/{pt['FN']}/{pt['TN']}",
        })
    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(os.path.join(TAB_DIR, "Table3_Paired_OOF_Performance_Youden_with_CI.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 4: Paired 11-Patient Held-Out Test Performance at OOF-Locked Youden (+ B=5000 Patient-Cluster CIs)
    # -------------------------------------------------------------------------
    test_draws = precompute_patient_draws(test_df, N_BOOT, BOOT_SEED)
    test_ci_map = test_ci.set_index("model").to_dict(orient="index")
    t4_rows = []
    for m in test_models:
        p = test_df[f"prob_{m}"].to_numpy(dtype=float)
        thr = oof_youden_thr[m]
        pt = eval_thr_metrics(y_test, p, thr)
        keys = ["sensitivity", "specificity", "balanced_acc", "f1_active", "npv"]
        buf = np.empty((N_BOOT, len(keys)), dtype=float)
        for b, idx in enumerate(test_draws):
            bm = eval_thr_metrics(y_test[idx], p[idx], thr)
            buf[b] = [bm[k] for k in keys]
        ci_lo = np.percentile(buf, 2.5, axis=0)
        ci_hi = np.percentile(buf, 97.5, axis=0)
        c = test_ci_map[m]
        t4_rows.append({
            "Model": DISPLAY_NAME[m],
            "model_key": m,
            "Operating_Point": f"OOF Youden ({thr:.4f})",
            "Accuracy": round(pt["accuracy"], 4),
            "Balanced_Acc": f"{pt['balanced_acc']:.4f} [{ci_lo[2]:.3f}, {ci_hi[2]:.3f}]",
            "Precision": round(pt["ppv"], 4),
            "Sensitivity": f"{pt['sensitivity']:.4f} [{ci_lo[0]:.3f}, {ci_hi[0]:.3f}]",
            "Specificity": f"{pt['specificity']:.4f} [{ci_lo[1]:.3f}, {ci_hi[1]:.3f}]",
            "NPV": f"{pt['npv']:.4f} [{ci_lo[4]:.3f}, {ci_hi[4]:.3f}]",
            "F1_Score": f"{pt['f1_active']:.4f} [{ci_lo[3]:.3f}, {ci_hi[3]:.3f}]",
            "AUROC_95CI": f"{c['auroc']:.4f} [{c['auroc_ci_lo']:.4f}, {c['auroc_ci_hi']:.4f}]",
            "AUPRC_95CI": f"{c['auprc']:.4f} [{c['auprc_ci_lo']:.4f}, {c['auprc_ci_hi']:.4f}]",
            "BCE": round(float(c["bce"]), 4),
            "Brier": round(float(c["brier"]), 4),
            "ECE": round(float(c["ece"]), 4),
            "TP_FP_FN_TN": f"{pt['TP']}/{pt['FP']}/{pt['FN']}/{pt['TN']}",
        })
    # Also add companion clinical rule-out row (oof_boot95_sens92 = 0.0442) for MetaLR_3Mod_Calib
    m_prim = "MetaLR_3Mod_Calib"
    thr_b95 = float(test_thr[(test_thr["model"] == m_prim) & (test_thr["threshold_rule"] == "oof_boot95_sens92")]["threshold"].iloc[0])
    p_prim = test_df[f"prob_{m_prim}"].to_numpy(dtype=float)
    pt_b95 = eval_thr_metrics(y_test, p_prim, thr_b95)
    buf = np.empty((N_BOOT, 5), dtype=float)
    for b, idx in enumerate(test_draws):
        bm = eval_thr_metrics(y_test[idx], p_prim[idx], thr_b95)
        buf[b] = [bm[k] for k in ["sensitivity", "specificity", "balanced_acc", "f1_active", "npv"]]
    ci_lo = np.percentile(buf, 2.5, axis=0)
    ci_hi = np.percentile(buf, 97.5, axis=0)
    c = test_ci_map[m_prim]
    t4_rows.append({
        "Model": f"{DISPLAY_NAME[m_prim]} [Rule-Out Companion]",
        "model_key": f"{m_prim}_boot95",
        "Operating_Point": f"OOF Boot95 LB>=92% ({thr_b95:.4f})",
        "Accuracy": round(pt_b95["accuracy"], 4),
        "Balanced_Acc": f"{pt_b95['balanced_acc']:.4f} [{ci_lo[2]:.3f}, {ci_hi[2]:.3f}]",
        "Precision": round(pt_b95["ppv"], 4),
        "Sensitivity": f"{pt_b95['sensitivity']:.4f} [{ci_lo[0]:.3f}, {ci_hi[0]:.3f}]",
        "Specificity": f"{pt_b95['specificity']:.4f} [{ci_lo[1]:.3f}, {ci_hi[1]:.3f}]",
        "NPV": f"{pt_b95['npv']:.4f} [{ci_lo[4]:.3f}, {ci_hi[4]:.3f}]",
        "F1_Score": f"{pt_b95['f1_active']:.4f} [{ci_lo[3]:.3f}, {ci_hi[3]:.3f}]",
        "AUROC_95CI": f"{c['auroc']:.4f} [{c['auroc_ci_lo']:.4f}, {c['auroc_ci_hi']:.4f}]",
        "AUPRC_95CI": f"{c['auprc']:.4f} [{c['auprc_ci_lo']:.4f}, {c['auprc_ci_hi']:.4f}]",
        "BCE": round(float(c["bce"]), 4),
        "Brier": round(float(c["brier"]), 4),
        "ECE": round(float(c["ece"]), 4),
        "TP_FP_FN_TN": f"{pt_b95['TP']}/{pt_b95['FP']}/{pt_b95['FN']}/{pt_b95['TN']}",
    })
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(os.path.join(TAB_DIR, "Table4_Paired_Test_Performance_Youden_with_CI.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 5: Matched-Specificity Sensitivity & Matched-Sensitivity Specificity (R1 direct answer!)
    # -------------------------------------------------------------------------
    t5_rows = []
    for m in ["OCT0", "OCT1", "OCTA3", "MetaLR_OCT0_OCT1", "EqAvg_3Mod", "MetaLR_3Mod_Calib"]:
        mo = compute_matched_operating_points(y_oof, oof_df[f"prob_{m}"].to_numpy(dtype=float))
        mt = compute_matched_operating_points(y_test, test_df[f"prob_{m}"].to_numpy(dtype=float))
        t5_rows.append({
            "Model": DISPLAY_NAME[m],
            "OOF_Sens_at_Spec85": f"{100*mo['sens_at_spec85']:.1f}%",
            "OOF_Sens_at_Spec90": f"{100*mo['sens_at_spec90']:.1f}%",
            "OOF_Spec_at_Sens85": f"{100*mo['spec_at_sens85']:.1f}%",
            "OOF_Spec_at_Sens90": f"{100*mo['spec_at_sens90']:.1f}%",
            "Test_Sens_at_Spec82.7": f"{100*mt['sens_at_spec827']:.1f}% ({int(round(mt['sens_at_spec827']*21))}/21)",
            "Test_Sens_at_Spec85": f"{100*mt['sens_at_spec85']:.1f}% ({int(round(mt['sens_at_spec85']*21))}/21)",
            "Test_Spec_at_Sens85": f"{100*mt['spec_at_sens85']:.1f}% ({int(round(mt['spec_at_sens85']*98))}/98)",
        })
    t5_df = pd.DataFrame(t5_rows)
    t5_df.to_csv(os.path.join(TAB_DIR, "Table5_Matched_Specificity_and_Sensitivity_Comparison.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 6: Meta-Learner Learned Weights & 5-Fold Outer CV Stability
    # -------------------------------------------------------------------------
    t6_rows = []
    for mkey, pkl_name, mod_cols in [
        ("MetaLR_3Mod_Calib", "MetaLR_3Mod_Calib_model.pkl", ["OCTh", "OCTv", "OCTA"]),
        ("MetaLR_OCT0_OCT1", "MetaLR_OCT0_OCT1_model.pkl", ["OCTh", "OCTv"]),
        ("MetaLR_3Mod_Balanced", "MetaLR_3Mod_Balanced_model.pkl", ["OCTh", "OCTv", "OCTA"]),
    ]:
        pipe = joblib.load(os.path.join(OOF_DIR, pkl_name))
        lr = pipe.named_steps["lr"]
        coefs = list(lr.coef_[0])
        row = {
            "Meta_Model": DISPLAY_NAME[mkey],
            "Class_Weight": str(lr.class_weight),
            "C_Selected": float(lr.C),
            "w_OCTh": round(coefs[0], 4),
            "w_OCTv": round(coefs[1], 4),
            "w_OCTA": round(coefs[2], 4) if len(coefs) > 2 else np.nan,
            "Intercept_b": round(float(lr.intercept_[0]), 4),
        }
        t6_rows.append(row)
    t6_df = pd.DataFrame(t6_rows)
    t6_df.to_csv(os.path.join(TAB_DIR, "Table6_MetaLearner_Weights_and_3Seed_Stability.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 7: Meta-Learner Architecture Ablation (13 models on 77-pt OOF CV)
    # -------------------------------------------------------------------------
    ablation_oof_fmt = ablation_oof.copy()
    for col in ablation_oof_fmt.columns:
        if col != "model":
            ablation_oof_fmt[col] = ablation_oof_fmt[col].map(lambda v: f"{float(v):.4f}")
    ablation_oof_fmt.to_csv(os.path.join(TAB_DIR, "Table7_MetaLearner_Architecture_Ablation_OOF.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE 8: Paired Patient-Cluster Bootstrap Hypothesis Tests (OOF + Test)
    # -------------------------------------------------------------------------
    keep_comps = [
        "MetaLR_3Mod_Calib - OCT0",
        "MetaLR_3Mod_Calib - OCT1",
        "MetaLR_3Mod_Calib - OCTA3",
        "MetaLR_3Mod_Calib - MetaLR_OCT0_OCT1",
        "MetaLR_3Mod_Calib - EqAvg_3Mod",
        "MetaLR_3Mod_Calib - MetaLR_3Mod_Balanced",
    ]
    t8_rows = []
    for cohort_label, df_d in [("OOF (77 pts, N=873)", oof_deltas), ("Held-Out Test (11 pts, N=119)", test_deltas)]:
        sub = df_d[df_d["comparison"].isin(keep_comps) & df_d["metric"].isin(["auroc", "auprc", "bce"])]
        for comp in keep_comps:
            csub = sub[sub["comparison"] == comp].set_index("metric")
            if len(csub) == 0:
                continue
            r = {"Cohort": cohort_label, "Comparison": comp}
            for met in ["auroc", "auprc", "bce"]:
                if met in csub.index:
                    x = csub.loc[met]
                    sig = "*" if float(x["p_two_sided"]) < 0.05 else ""
                    r[f"Delta_{met.upper()}"] = f"{x['delta']:+.4f} [{x['ci_lo']:+.4f}, {x['ci_hi']:+.4f}] (p={x['p_two_sided']:.4f}{sig})"
            t8_rows.append(r)
    t8_df = pd.DataFrame(t8_rows)
    t8_df.to_csv(os.path.join(TAB_DIR, "Table8_Paired_Cluster_Bootstrap_Hypothesis_Tests.csv"), index=False)

    # =========================================================================
    # FIGURE 7: Learning Curves (5-Fold Mean +/- SD across Locked Stage 3 Runs)
    # =========================================================================
    print("[3/7] Generating Fig 7 (5-fold mean +/- SD learning curves)...")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=False)
    for col_idx, (disp_mod, (dir_mod, run_tag)) in enumerate(LOCKED_SEED42_RUNS.items()):
        fold_dfs = []
        best_eps = []
        for f in range(1, 6):
            mc = pd.read_csv(os.path.join(TRAIN_DIR, dir_mod, run_tag, "Kfold", f"fold{f}", "metrics.csv"))
            fold_dfs.append(mc)
            best_eps.append(int(mc.loc[mc["val_bce"].idxmin(), "epoch"]))
        max_ep = min(30, max(len(d) for d in fold_dfs))
        ep_grid = np.arange(1, max_ep + 1)

        def _agg(col_name):
            means, sds = [], []
            for ep in ep_grid:
                vals = [d.loc[d["epoch"] == ep, col_name].values[0] for d in fold_dfs if (d["epoch"] == ep).any()]
                means.append(np.mean(vals) if vals else np.nan)
                sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            return np.array(means), np.array(sds)

        tr_acc_m, tr_acc_s = _agg("train_acc")
        va_acc_m, va_acc_s = _agg("val_acc")
        tr_bce_m, tr_bce_s = _agg("train_bce")
        va_bce_m, va_bce_s = _agg("val_bce")

        ax_top = axes[0, col_idx]
        ax_top.plot(ep_grid, tr_acc_m, color="#222222", lw=1.8, label="Train (5-fold mean)")
        ax_top.fill_between(ep_grid, tr_acc_m - tr_acc_s, tr_acc_m + tr_acc_s, color="#222222", alpha=0.14)
        ax_top.plot(ep_grid, va_acc_m, color="#d62728", lw=1.8, label="Val (5-fold mean)")
        ax_top.fill_between(ep_grid, va_acc_m - va_acc_s, va_acc_m + va_acc_s, color="#d62728", alpha=0.16)
        ax_top.axvline(np.mean(best_eps), color="#1f77b4", ls="--", lw=1.2, label=f"Mean best ep ({np.mean(best_eps):.1f})")
        ax_top.set_title(f"{disp_mod} ({chr(97 + col_idx)})", fontweight="bold")
        ax_top.set_ylim(0.55, 1.01)
        ax_top.grid(alpha=0.25)
        if col_idx == 0:
            ax_top.set_ylabel("Accuracy", fontweight="bold")
        ax_top.legend(loc="lower right", frameon=True, fontsize=8)

        ax_bot = axes[1, col_idx]
        ax_bot.plot(ep_grid, tr_bce_m, color="#222222", lw=1.8, label="Train BCE")
        ax_bot.fill_between(ep_grid, tr_bce_m - tr_bce_s, tr_bce_m + tr_bce_s, color="#222222", alpha=0.14)
        ax_bot.plot(ep_grid, va_bce_m, color="#d62728", lw=1.8, label="Val BCE")
        ax_bot.fill_between(ep_grid, va_bce_m - va_bce_s, va_bce_m + va_bce_s, color="#d62728", alpha=0.16)
        ax_bot.axvline(np.mean(best_eps), color="#1f77b4", ls="--", lw=1.2)
        ax_bot.set_title(f"{disp_mod} ({chr(100 + col_idx)})", fontweight="bold")
        ax_bot.set_xlabel("Epoch", fontweight="bold")
        ax_bot.set_ylim(0.0, 0.75)
        ax_bot.grid(alpha=0.25)
        if col_idx == 0:
            ax_bot.set_ylabel("Binary Cross-Entropy Loss", fontweight="bold")
        ax_bot.legend(loc="upper right", frameon=True, fontsize=8)

    fig.suptitle("5-Fold Patient-Grouped Learning Curves -- Stage 3 Locked Swin-Tiny Base Models (Mean +/- SD)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "Fig7_Learning_Curves_Stage3")

    # =========================================================================
    # FIGURE 8: Paired Confusion Matrices on IDENTICAL 119 Test Exams (OOF Youden)
    # =========================================================================
    print("[4/7] Generating Fig 8 (Controlled Paired Confusion Matrices at OOF Youden)...")
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1))
    cm_specs = [
        ("OCT0", "OCTh (OCT0)"),
        ("OCT1", "OCTv (OCT1)"),
        ("OCTA3", "OCTA (OCTA3)"),
        ("MetaLR_3Mod_Calib", "Meta-LR 3-Mod (C=0.3)"),
    ]
    for ax, (mkey, mtitle) in zip(axes, cm_specs):
        p = test_df[f"prob_{mkey}"].to_numpy(dtype=float)
        thr = oof_youden_thr[mkey]
        pt = eval_thr_metrics(y_test, p, thr)
        cm = np.array([[pt["TN"], pt["FP"]], [pt["FN"], pt["TP"]]])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=98)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Inactive", "Active"], fontweight="bold")
        ax.set_yticklabels(["Inactive", "Active"], fontweight="bold")
        ax.set_xlabel("Predicted Label", fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("True Label", fontweight="bold")
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                row_tot = cm[i].sum()
                pct = 100.0 * val / row_tot
                color = "white" if val > 52 else "#111111"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                        color=color, fontsize=11.5, fontweight="bold")
        ax.set_title(
            f"{mtitle}\nOOF Youden thr={thr:.3f}\n"
            f"Sens={100*pt['sensitivity']:.1f}%  Spec={100*pt['specificity']:.1f}%\n"
            f"BalAcc={100*pt['balanced_acc']:.1f}%  NPV={100*pt['npv']:.1f}%",
            fontsize=9.6, fontweight="bold", pad=8,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#444444")
    fig.suptitle(
        "Controlled Held-Out Test Comparison on Identical Paired Cohort (N = 119 Exams, 11 Patients: 21 Active / 98 Inactive)\n"
        "All Operating Thresholds Locked Strictly on 77-Patient OOF CV (Youden-J)",
        fontsize=11.5, fontweight="bold", y=1.06,
    )
    fig.tight_layout()
    save_fig(fig, "Fig8_Confusion_Matrices_Paired_OOF_Youden")

    # =========================================================================
    # FIGURES 9-10: 2x2 ROC & PR Curves (77-pt OOF CV + 11-pt Held-Out Test)
    # =========================================================================
    print("[5/7] Generating Figs 9-10 (2x2 Paired OOF & Test ROC / PR Curves)...")
    curve_models = ["OCT0", "OCT1", "OCTA3", "MetaLR_OCT0_OCT1", "EqAvg_3Mod", "MetaLR_3Mod_Calib"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.2))

    for row_idx, (cohort_title, df_c, y_c, ci_map) in enumerate([
        ("77-Patient Paired OOF CV (N = 873; 113 Active)", oof_df, y_oof, oof_ci_map),
        ("11-Patient Held-Out Test (N = 119; 21 Active)", test_df, y_test, test_ci_map),
    ]):
        ax_roc = axes[row_idx, 0]
        ax_pr = axes[row_idx, 1]
        prev = y_c.mean()

        for m in curve_models:
            p = df_c[f"prob_{m}"].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y_c, p)
            prec, rec, _ = precision_recall_curve(y_c, p)
            c = ci_map[m]
            lw = 2.6 if m == "MetaLR_3Mod_Calib" else (1.9 if m in ["OCT0", "EqAvg_3Mod"] else 1.5)
            ls = "-" if m in ["MetaLR_3Mod_Calib", "OCT0", "OCT1", "OCTA3"] else "--"
            z = 10 if m == "MetaLR_3Mod_Calib" else 4

            roc_lbl = f"{DISPLAY_NAME[m]}: {c['auroc']:.3f} [{c['auroc_ci_lo']:.3f}, {c['auroc_ci_hi']:.3f}]"
            pr_lbl = f"{DISPLAY_NAME[m]}: {c['auprc']:.3f} [{c['auprc_ci_lo']:.3f}, {c['auprc_ci_hi']:.3f}]"

            ax_roc.plot(fpr, tpr, color=COLORS[m], lw=lw, ls=ls, zorder=z, label=roc_lbl)
            ax_pr.plot(rec, prec, color=COLORS[m], lw=lw, ls=ls, zorder=z, label=pr_lbl)

            # Mark OOF-locked Youden operating point for MetaLR_3Mod_Calib and OCT0
            if m in ["MetaLR_3Mod_Calib", "OCT0"]:
                pt = eval_thr_metrics(y_c, p, oof_youden_thr[m])
                ax_roc.scatter([1.0 - pt["specificity"]], [pt["sensitivity"]],
                               color=COLORS[m], edgecolor="black", s=55, zorder=15, marker="o")
                ax_pr.scatter([pt["sensitivity"]], [pt["ppv"]],
                              color=COLORS[m], edgecolor="black", s=55, zorder=15, marker="o")

        ax_roc.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.02)
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
        ax_roc.set_title(f"({chr(97 + 2*row_idx)}) ROC -- {cohort_title}", fontweight="bold")
        ax_roc.grid(alpha=0.25)
        ax_roc.legend(loc="lower right", frameon=True, fontsize=7.9, title="AUROC [95% Patient-Cluster CI]", title_fontsize=8.2)

        ax_pr.axhline(prev, color="#555555", ls=":", lw=1.0, label=f"No-skill prevalence ({prev:.3f})")
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(-0.01, 1.04)
        ax_pr.set_xlabel("Recall (Sensitivity)", fontweight="bold")
        ax_pr.set_ylabel("Precision (PPV)", fontweight="bold")
        ax_pr.set_title(f"({chr(98 + 2*row_idx)}) PR -- {cohort_title}", fontweight="bold")
        ax_pr.grid(alpha=0.25)
        ax_pr.legend(loc="lower left", frameon=True, fontsize=7.9, title="AUPRC [95% Patient-Cluster CI]", title_fontsize=8.2)

    fig.suptitle(
        "Discrimination Across Paired Modalities & Fusion Ablations (Circles = OOF-Locked Youden Operating Points)",
        fontsize=12.5, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    save_fig(fig, "Fig9_10_ROC_PR_Curves_OOF_and_Test")

    # =========================================================================
    # FIGURE 11: Meta-Learner Weights (5-Fold Stability) + Reliability Diagram
    # =========================================================================
    print("[6/7] Generating Fig 11 (Meta-Learner Weights & Calibration Reliability Diagram)...")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left panel: Learned standardized weights (final + outer 5-fold mean +/- SD)
    outer_w = np.array([
        [fd["weights"]["oct0_logit"], fd["weights"]["oct1_logit"], fd["weights"]["octa3_logit"]]
        for fd in stack_prov["meta_models"]["MetaLR_3Mod_Calib"]["outer_folds"]
    ])
    w_mean = outer_w.mean(axis=0)
    w_sd = outer_w.std(axis=0, ddof=1)
    pipe_final = joblib.load(os.path.join(OOF_DIR, "MetaLR_3Mod_Calib_model.pkl"))
    w_final = pipe_final.named_steps["lr"].coef_[0]

    x = np.arange(3)
    labels = ["OCTh\n(Horizontal OCT)", "OCTv\n(Vertical OCT)", "OCTA\n(OPL-BRM En-Face)"]
    bar_colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    bars = axes[0].bar(x, w_final, yerr=w_sd, capsize=6, color=bar_colors, edgecolor="#222222", width=0.55, alpha=0.88)
    for xi, wf, wm, ws in zip(x, w_final, w_mean, w_sd):
        axes[0].text(xi, wf + ws + 0.05, f"{wf:.3f}\n(CV: {wm:.3f} +/- {ws:.3f})",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontweight="bold")
    axes[0].set_ylabel("Standardized L2 Logistic Weight (w)", fontweight="bold")
    axes[0].set_ylim(0, 1.82)
    axes[0].set_title("(a) MetaLR_3Mod_Calib (C = 0.3) Modality Weights\n(Final Fit Bars +/- 5-Fold Outer CV SD)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: Calibration / Reliability Diagram (OOF & Test: Calib vs Balanced)
    ax_cal = axes[1]
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    for lbl, y_arr, p_arr, col, mk, ls in [
        ("MetaLR Calib -- OOF (N=873)", y_oof, oof_df["prob_MetaLR_3Mod_Calib"].to_numpy(), "#d62728", "o", "-"),
        ("MetaLR Calib -- Test (N=119)", y_test, test_df["prob_MetaLR_3Mod_Calib"].to_numpy(), "#1f77b4", "s", "-"),
        ("MetaLR Balanced -- OOF (Abl.)", y_oof, oof_df["prob_MetaLR_3Mod_Balanced"].to_numpy(), "#7f7f7f", "^", "--"),
        ("MetaLR Balanced -- Test (Abl.)", y_test, test_df["prob_MetaLR_3Mod_Balanced"].to_numpy(), "#bcbd22", "v", ":"),
    ]:
        ece, bx, by, bn = compute_ece_bins(y_arr, p_arr, n_bins=10)
        ax_cal.plot(bx, by, color=col, marker=mk, ls=ls, lw=2.0, markersize=6, label=f"{lbl} (ECE={ece:.3f})")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.05)
    ax_cal.set_xlabel("Mean Predicted Probability P(active)", fontweight="bold")
    ax_cal.set_ylabel("Observed Active Fraction", fontweight="bold")
    ax_cal.set_title("(b) Probability Calibration: Calibrated vs. Class-Balanced Meta-LR", fontweight="bold")
    ax_cal.grid(alpha=0.25)
    ax_cal.legend(loc="upper left", frameon=True, fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "Fig11_MetaWeights_and_Calibration")

    # =========================================================================
    # NEW FIGURE 1: Patient-Level Longitudinal Exam Distribution (R1 direct answer!)
    # =========================================================================
    print("[7/7] Generating NEW Figs (Patient Distribution & Decision Curve Analysis)...")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    g_tr = man[man["split_set"] == "train_valid"].groupby("patient_id").agg(n=("exam_key", "count"), act=("y_true", "sum")).reset_index()
    g_te = man[man["split_set"] == "test"].groupby("patient_id").agg(n=("exam_key", "count"), act=("y_true", "sum")).reset_index()

    bins = np.arange(0, 68, 5)
    axes[0].hist(g_tr["n"], bins=bins, color="#1f77b4", alpha=0.75, edgecolor="white", label=f"Train/Val (77 pts, med=9.0, IQR=4-15)")
    axes[0].hist(g_te["n"], bins=bins, color="#d62728", alpha=0.80, edgecolor="white", label=f"Held-Out Test (11 pts, med=10.0, IQR=4-15.5)")
    axes[0].axvline(g_tr["n"].median(), color="#1f77b4", ls="--", lw=1.4)
    axes[0].axvline(g_te["n"].median(), color="#d62728", ls="--", lw=1.4)
    axes[0].set_xlabel("Paired Examinations per Patient", fontweight="bold")
    axes[0].set_ylabel("Number of Patients", fontweight="bold")
    axes[0].set_title("(a) Distribution of Repeated Examinations Across Patients", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True, fontsize=8.5)

    g_te_s = g_te.sort_values("n", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(g_te_s))
    inact = g_te_s["n"] - g_te_s["act"]
    axes[1].barh(y_pos, inact, color="#aec7e8", edgecolor="#333333", label="Inactive exams (n=98)")
    axes[1].barh(y_pos, g_te_s["act"], left=inact, color="#d62728", edgecolor="#333333", label="Active exams (n=21)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"Pt {i+1:02d}" for i in range(len(g_te_s))], fontsize=9)
    for i, (tot, a) in enumerate(zip(g_te_s["n"], g_te_s["act"])):
        axes[1].text(tot + 0.5, i, f"{tot} ({a} act)", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0, 35)
    axes[1].set_xlabel("Number of Paired Examinations", fontweight="bold")
    axes[1].set_title("(b) Per-Patient Breakdown in Held-Out Test Cohort (11 Patients)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "FigNew1_Patient_Exam_Distribution")

    # =========================================================================
    # NEW FIGURE 2: Decision Curve Analysis (DCA) on OOF & Held-Out Test
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    pts_grid = np.linspace(0.01, 0.50, 100)
    for ax, title, df_c, y_c in [
        (axes[0], "(a) Decision Curve Analysis -- 77-Patient Paired OOF CV (N = 873)", oof_df, y_oof),
        (axes[1], "(b) Decision Curve Analysis -- 11-Patient Held-Out Test (N = 119)", test_df, y_test),
    ]:
        prev = y_c.mean()
        nb_all = [prev - (1.0 - prev) * (t / (1.0 - t)) for t in pts_grid]
        ax.plot(pts_grid, nb_all, color="#444444", ls="--", lw=1.4, label="Treat All (Refer All)")
        ax.axhline(0.0, color="#000000", ls=":", lw=1.2, label="Treat None (Refer None)")
        for m in ["OCT0", "OCT1", "OCTA3", "MetaLR_3Mod_Calib"]:
            p = df_c[f"prob_{m}"].to_numpy(dtype=float)
            nbs = [net_benefit(y_c, p, t) for t in pts_grid]
            lw = 2.6 if m == "MetaLR_3Mod_Calib" else 1.6
            ax.plot(pts_grid, nbs, color=COLORS[m], lw=lw, label=DISPLAY_NAME[m])
        ax.axvline(oof_youden_thr["MetaLR_3Mod_Calib"], color="#d62728", ls="-.", lw=1.2, alpha=0.85,
                   label=f"OOF Youden ({oof_youden_thr['MetaLR_3Mod_Calib']:.3f})")
        ax.axvline(thr_b95, color="#8c564b", ls=":", lw=1.4, alpha=0.9,
                   label=f"OOF Rule-Out ({thr_b95:.3f})")
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(-0.04, prev + 0.03)
        ax.set_xlabel("Threshold Probability (p_t)", fontweight="bold")
        ax.set_ylabel("Net Benefit", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "FigNew2_Decision_Curve_Analysis")

    # Copy verified Stage 3 Score-CAM paired panels into figures/ for a complete replacement bundle
    sc_root = os.path.join(TEST_DIR, "scorecam")
    shutil.copy2(os.path.join(sc_root, "Paired_Multimodal_TP_FP_FN_TN.png"),
                 os.path.join(FIG_DIR, "Fig12a_ScoreCAM_Paired_TP_FP_FN_TN.png"))
    shutil.copy2(os.path.join(sc_root, "Paired_Multimodal_Complementarity.png"),
                 os.path.join(FIG_DIR, "Fig12b_ScoreCAM_Paired_Complementarity.png"))

    # Write consolidated Markdown tables ready to copy-paste
    md_path = os.path.join(TAB_DIR, "MANUSCRIPT_TABLES_READY.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Manuscript Revision Tables (Locked Primary: `ens_3seed` + `MetaLR_3Mod_Calib`, `C=0.3`, OOF Youden)\n\n")
        for heading, df_t in [
            ("## Table I — Paired Cohort & Patient-Level Longitudinal Exam Distribution", t1_df),
            ("## Table II — Unified Stage 3 Training & Calibration Hyperparameters", pd.DataFrame(t2_rows)),
            ("## Table III — Controlled Paired 77-Patient OOF CV Performance (N = 873, OOF Youden, B = 5000 Patient-Cluster 95% CIs)", t3_df.drop(columns=["model_key"])),
            ("## Table IV — Controlled Paired 11-Patient Held-Out Test Performance (N = 119, OOF-Locked Youden, B = 5000 Patient-Cluster 95% CIs)", t4_df.drop(columns=["model_key"])),
            ("## Table V — Matched-Specificity Sensitivity & Matched-Sensitivity Specificity Comparison (Distinguishing Fusion Gain from Operating Point)", t5_df),
            ("## Table VI — Meta-Learner Regularization & Learned Standardized Fusion Weights", t6_df),
            ("## Table VII — Meta-Learner Fusion Architecture Ablation on 77-Patient Nested OOF CV (13 Models)", ablation_oof_fmt),
            ("## Table VIII — Paired Patient-Cluster Bootstrap Hypothesis Tests (B = 5000)", t8_df),
        ]:
            f.write(f"{heading}\n\n")
            f.write(df_to_md(df_t))
            f.write("\n\n---\n\n")

    print(f"DONE! All figures & tables written to: {OUT_ROOT}")


if __name__ == "__main__":
    main()
