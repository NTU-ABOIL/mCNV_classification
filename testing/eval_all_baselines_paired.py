#!/usr/bin/env python3
"""
Unified Controlled Paired Baseline Stacking & Held-Out Test Evaluation.

Evaluates ALL backbones and fusion architectures on the EXACT SAME paired split
(master_manifest_paired_5fold.csv: 77 pts / 873 OOF exams; 11 pts / 119 Test exams):
  1. VGG16            (OCTh, OCTv, OCTA + leakage-free nested MetaLR_3Mod_Calib)
  2. EfficientNet-B0  (OCTh, OCTv, OCTA + leakage-free nested MetaLR_3Mod_Calib)
  3. ConvNeXt-Tiny    (OCTh, OCTv, OCTA + leakage-free nested MetaLR_3Mod_Calib)
  4. RETFound (ViT-L) (OCTh, OCTv, OCTA + leakage-free nested MetaLR_3Mod_Calib)
  5. E2E 3-Branch Swin-Tiny Cross-Attention + Concatenation Mid-Fusion
  6. Swin-Tiny Stage 3 (single_seed42 & ens_3seed — loaded from locked Stage 3 outputs)

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/baseline_comparison_paired/
  - all_baselines_oof_summary.csv
  - all_baselines_test_summary.csv
  - all_baselines_meta_weights.csv
  - all_baselines_paired_deltas_vs_swin_ens3.csv
  - BASELINE_COMPARISON_SUMMARY.md
"""

import os
import sys
import glob
import json
import time
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit as sigmoid

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    roc_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training"))
from Swin_model_factory import create_model  # noqa: E402

MANIFEST_PATH = os.path.join(
    PROJECT_ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv"
)
CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
OOF_ROOT = os.path.join(PROJECT_ROOT, "outputs", "oof_predictions")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "baseline_comparison_paired")

IMG_SIZE = 224
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
N_BOOT = 5000
BOOT_SEED = 42
PATH_COL = {"OCT0": "oct0_image_path", "OCT1": "oct1_image_path", "OCTA3": "octa3_image_path"}


class SimpleImgDataset(Dataset):
    def __init__(self, paths, tfm):
        self.paths = list(paths)
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tfm(Image.open(self.paths[i]).convert("RGB"))


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        nb = int(m.sum())
        if nb > 0:
            ece += (nb / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def eval_continuous(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return {
        "auroc": float(roc_auc_score(y, pc)),
        "auprc": float(average_precision_score(y, pc)),
        "bce": float(log_loss(y, pc)),
        "brier": float(brier_score_loss(y, pc)),
        "ece": compute_ece(y, pc, 10),
    }


def eval_thr(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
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
    return {
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "balanced_acc": float(0.5 * (sens + spec)),
        "ppv": float(ppv), "sensitivity": float(sens), "specificity": float(spec),
        "npv": float(npv), "f1_active": float(f1),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def youden_thr(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thrs = roc_curve(y, p)
    return float(thrs[int(np.argmax(tpr - fpr))])


def precompute_patient_draws(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    rng = np.random.default_rng(seed)
    y = df["y_true"].to_numpy(dtype=int)
    pats = df["patient_id"].astype(str).to_numpy()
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


def cluster_ci(y: np.ndarray, p: np.ndarray, draws: list):
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    aucs = np.empty(len(draws))
    prs = np.empty(len(draws))
    bces = np.empty(len(draws))
    for b, idx in enumerate(draws):
        yi, pi = y[idx], pc[idx]
        aucs[b] = roc_auc_score(yi, pi)
        prs[b] = average_precision_score(yi, pi)
        bces[b] = log_loss(yi, pi)
    return {
        "auroc_ci_lo": float(np.percentile(aucs, 2.5)), "auroc_ci_hi": float(np.percentile(aucs, 97.5)),
        "auprc_ci_lo": float(np.percentile(prs, 2.5)), "auprc_ci_hi": float(np.percentile(prs, 97.5)),
        "bce_ci_lo": float(np.percentile(bces, 2.5)), "bce_ci_hi": float(np.percentile(bces, 97.5)),
    }


def paired_delta_test(y: np.ndarray, p_ref: np.ndarray, p_cmp: np.ndarray, draws: list):
    pr = np.clip(p_ref, 1e-7, 1.0 - 1e-7)
    pc = np.clip(p_cmp, 1e-7, 1.0 - 1e-7)
    d_auc = np.empty(len(draws))
    d_pr = np.empty(len(draws))
    d_bce = np.empty(len(draws))
    for b, idx in enumerate(draws):
        yi = y[idx]
        d_auc[b] = roc_auc_score(yi, pr[idx]) - roc_auc_score(yi, pc[idx])
        d_pr[b] = average_precision_score(yi, pr[idx]) - average_precision_score(yi, pc[idx])
        d_bce[b] = log_loss(yi, pr[idx]) - log_loss(yi, pc[idx])

    def _p(arr):
        return float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))

    return {
        "d_auroc": float(roc_auc_score(y, pr) - roc_auc_score(y, pc)),
        "d_auroc_ci": f"[{np.percentile(d_auc, 2.5):+.4f}, {np.percentile(d_auc, 97.5):+.4f}]",
        "p_auroc": _p(d_auc),
        "d_auprc": float(average_precision_score(y, pr) - average_precision_score(y, pc)),
        "d_auprc_ci": f"[{np.percentile(d_pr, 2.5):+.4f}, {np.percentile(d_pr, 97.5):+.4f}]",
        "p_auprc": _p(d_pr),
        "d_bce": float(log_loss(y, pr) - log_loss(y, pc)),
        "d_bce_ci": f"[{np.percentile(d_bce, 2.5):+.4f}, {np.percentile(d_bce, 97.5):+.4f}]",
        "p_bce": _p(d_bce),
    }


def find_latest_run(model_name: str, modality: str, prefix: str = "PairedBase_"):
    base = os.path.join(OOF_ROOT, model_name, modality)
    if not os.path.isdir(base):
        return None
    cands = sorted([d for d in os.listdir(base) if d.startswith(prefix) and os.path.isfile(os.path.join(base, d, "all_folds_oof.csv"))])
    return cands[-1] if cands else None


def fit_nested_meta_lr(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: np.ndarray):
    """Exact same nested patient-grouped L2 MetaLR_3Mod_Calib protocol as Stage 3."""
    oof_prob = np.zeros(len(y), dtype=np.float64)
    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        best_c, best_loss = 1.0, 1e9
        inner_cv = StratifiedGroupKFold(n_splits=4)
        for c in C_GRID:
            losses = []
            for itr, iva in inner_cv.split(X[tr], y[tr], groups[tr]):
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(C=c, max_iter=2000, solver="lbfgs")),
                ])
                pipe.fit(X[tr][itr], y[tr][itr])
                pr = np.clip(pipe.predict_proba(X[tr][iva])[:, 1], 1e-7, 1.0 - 1e-7)
                losses.append(log_loss(y[tr][iva], pr))
            ml = float(np.mean(losses))
            if ml < best_loss:
                best_loss, best_c = ml, c
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=best_c, max_iter=2000, solver="lbfgs")),
        ])
        pipe.fit(X[tr], y[tr])
        oof_prob[va] = pipe.predict_proba(X[va])[:, 1]

    # Final locked model fitted on full 77-patient OOF with 5-fold inner CV for C
    best_c, best_loss = 1.0, 1e9
    outer_cv = StratifiedGroupKFold(n_splits=5)
    for c in C_GRID:
        losses = []
        for itr, iva in outer_cv.split(X, y, groups):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=c, max_iter=2000, solver="lbfgs")),
            ])
            pipe.fit(X[itr], y[itr])
            pr = np.clip(pipe.predict_proba(X[iva])[:, 1], 1e-7, 1.0 - 1e-7)
            losses.append(log_loss(y[iva], pr))
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss, best_c = ml, c
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=best_c, max_iter=2000, solver="lbfgs")),
    ])
    final_pipe.fit(X, y)
    return oof_prob, final_pipe, best_c


@torch.no_grad()
def infer_test_5fold_logits(model_name: str, modality: str, run_tag: str, test_df: pd.DataFrame, device: torch.device):
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(SimpleImgDataset(test_df[PATH_COL[modality]], tfm), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    fold_cal_logits = []
    for f in range(1, 6):
        ckpt_p = os.path.join(CKPT_ROOT, model_name, modality, run_tag, "Kfold", f"fold{f}", "model_best.pth")
        raw = torch.load(ckpt_p, map_location=device, weights_only=False)
        sd = raw.get("model_state_dict", raw.get("state_dict", raw))
        temp = max(float(raw.get("temperature", 1.0)), 1e-6)
        model = create_model(model_name, num_classes=1, pretrained=False, drop_rate=0.2)
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        zs = []
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            zs.append(model(xb).view(-1).float().cpu().numpy())
        fold_cal_logits.append(np.concatenate(zs) / temp)
        del model
        torch.cuda.empty_cache()
    return np.mean(np.stack(fold_cal_logits, axis=0), axis=0)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = pd.read_csv(MANIFEST_PATH)
    oof_base = man[man["split_set"] == "train_valid"][["exam_key", "patient_id", "y_true", "fold_id"]].copy().reset_index(drop=True)
    test_base = man[man["split_set"] == "test"][["exam_key", "patient_id", "y_true", "oct0_image_path", "oct1_image_path", "octa3_image_path"]].copy().reset_index(drop=True)

    y_oof = oof_base["y_true"].to_numpy(dtype=int)
    y_test = test_base["y_true"].to_numpy(dtype=int)
    oof_draws = precompute_patient_draws(oof_base)
    test_draws = precompute_patient_draws(test_base)

    oof_preds_all = {}
    test_preds_all = {}
    meta_weight_rows = []

    # 1. Load locked Stage 3 Swin-Tiny (ens_3seed and single_seed42)
    for mode_key, label_prefix in [("ens_3seed", "Swin-Tiny (3-Seed Ens)"), ("single_seed42", "Swin-Tiny (Seed42)")]:
        o_df = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", "meta_stacking_stage3", mode_key, "all_models_oof_predictions.csv"))
        t_df = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", "final_test_evaluation_stage3", mode_key, "heldout_test_predictions.csv"))
        o_m = oof_base[["exam_key"]].merge(o_df, on="exam_key", how="left")
        t_m = test_base[["exam_key"]].merge(t_df, on="exam_key", how="left")
        for mcol, disp in [("prob_OCT0", f"{label_prefix} | OCTh"), ("prob_OCT1", f"{label_prefix} | OCTv"),
                           ("prob_OCTA3", f"{label_prefix} | OCTA"), ("prob_MetaLR_3Mod_Calib", f"{label_prefix} | Meta-LR")]:
            oof_preds_all[disp] = o_m[mcol].to_numpy(dtype=float)
            test_preds_all[disp] = t_m[mcol].to_numpy(dtype=float)

    # 2. Evaluate all 4 newly trained single-modality backbones + nested MetaLR_3Mod_Calib
    for model_name, nice_name in [
        ("vgg16", "VGG16 (Seed42)"),
        ("efficientnet_b0", "EfficientNet-B0 (Seed42)"),
        ("convnext_tiny", "ConvNeXt-Tiny (Seed42)"),
        ("retfound", "RETFound-OCT (Seed42)"),
    ]:
        runs = {mod: find_latest_run(model_name, mod) for mod in ["OCT0", "OCT1", "OCTA3"]}
        if any(v is None for v in runs.values()):
            print(f"[SKIP] {model_name}: missing runs -> {runs}", flush=True)
            continue
        print(f"\n[EVAL] {nice_name} | runs={runs}", flush=True)
        oof_logits, test_logits = {}, {}
        for mod, mlabel in [("OCT0", "OCTh"), ("OCT1", "OCTv"), ("OCTA3", "OCTA")]:
            od = pd.read_csv(os.path.join(OOF_ROOT, model_name, mod, runs[mod], "all_folds_oof.csv"))
            om = oof_base[["exam_key"]].merge(od[["exam_key", "logit_calib", "prob_calib"]], on="exam_key", how="left")
            assert om["logit_calib"].isna().sum() == 0, f"NaN OOF logits in {model_name} {mod}"
            oof_logits[mod] = om["logit_calib"].to_numpy(dtype=float)
            oof_preds_all[f"{nice_name} | {mlabel}"] = om["prob_calib"].to_numpy(dtype=float)

            tl = infer_test_5fold_logits(model_name, mod, runs[mod], test_base, device)
            test_logits[mod] = tl
            test_preds_all[f"{nice_name} | {mlabel}"] = sigmoid(tl)

        X_oof = np.column_stack([oof_logits["OCT0"], oof_logits["OCT1"], oof_logits["OCTA3"]])
        X_test = np.column_stack([test_logits["OCT0"], test_logits["OCT1"], test_logits["OCTA3"]])
        meta_oof_p, pipe, best_c = fit_nested_meta_lr(
            X_oof, y_oof, oof_base["patient_id"].astype(str).to_numpy(), oof_base["fold_id"].to_numpy(dtype=int)
        )
        meta_test_p = pipe.predict_proba(X_test)[:, 1]
        oof_preds_all[f"{nice_name} | Meta-LR"] = meta_oof_p
        test_preds_all[f"{nice_name} | Meta-LR"] = meta_test_p

        lr = pipe.named_steps["lr"]
        meta_weight_rows.append({
            "Backbone": nice_name, "C": best_c,
            "w_OCTh": round(float(lr.coef_[0][0]), 4),
            "w_OCTv": round(float(lr.coef_[0][1]), 4),
            "w_OCTA": round(float(lr.coef_[0][2]), 4),
            "intercept": round(float(lr.intercept_[0]), 4),
        })

    # 3. Load End-to-End 3-Branch Swin Mid-Fusion
    e2e_base = os.path.join(OOF_ROOT, "e2e_swin_midfusion")
    if os.path.isdir(e2e_base):
        e2e_cands = sorted([d for d in os.listdir(e2e_base) if os.path.isfile(os.path.join(e2e_base, d, "all_folds_oof.csv"))])
        if e2e_cands:
            er = e2e_cands[-1]
            eo = pd.read_csv(os.path.join(e2e_base, er, "all_folds_oof.csv"))
            et = pd.read_csv(os.path.join(e2e_base, er, "heldout_test_preds.csv"))
            eo_m = oof_base[["exam_key"]].merge(eo[["exam_key", "prob_calib"]], on="exam_key", how="left")
            et_m = test_base[["exam_key"]].merge(et[["exam_key", "prob_calib"]], on="exam_key", how="left")
            oof_preds_all["E2E Swin-Tiny CrossAttn+Concat (Seed42)"] = eo_m["prob_calib"].to_numpy(dtype=float)
            test_preds_all["E2E Swin-Tiny CrossAttn+Concat (Seed42)"] = et_m["prob_calib"].to_numpy(dtype=float)
            print(f"\n[EVAL] Loaded E2E Swin CrossAttn+Concat: {er}", flush=True)

    # 4. Build OOF & Test Summary Tables (OOF-locked Youden + B=5000 Patient-Cluster 95% CIs)
    oof_rows, test_rows = [], []
    for name in oof_preds_all.keys():
        po = oof_preds_all[name]
        pt = test_preds_all[name]
        thr = youden_thr(y_oof, po)

        co = eval_continuous(y_oof, po)
        cio = cluster_ci(y_oof, po, oof_draws)
        to = eval_thr(y_oof, po, thr)
        oof_rows.append({
            "Model": name, "OOF_Youden_Thr": round(thr, 4),
            "AUROC": f"{co['auroc']:.4f} [{cio['auroc_ci_lo']:.3f}, {cio['auroc_ci_hi']:.3f}]",
            "AUPRC": f"{co['auprc']:.4f} [{cio['auprc_ci_lo']:.3f}, {cio['auprc_ci_hi']:.3f}]",
            "BCE": round(co["bce"], 4), "ECE": round(co["ece"], 4),
            "BalAcc": round(to["balanced_acc"], 4),
            "Sens": round(to["sensitivity"], 4), "Spec": round(to["specificity"], 4),
            "F1": round(to["f1_active"], 4), "NPV": round(to["npv"], 4),
            "TP_FP_FN_TN": f"{to['TP']}/{to['FP']}/{to['FN']}/{to['TN']}",
        })

        ct = eval_continuous(y_test, pt)
        cit = cluster_ci(y_test, pt, test_draws)
        tt = eval_thr(y_test, pt, thr)
        test_rows.append({
            "Model": name, "OOF_Youden_Thr": round(thr, 4),
            "AUROC": f"{ct['auroc']:.4f} [{cit['auroc_ci_lo']:.3f}, {cit['auroc_ci_hi']:.3f}]",
            "AUPRC": f"{ct['auprc']:.4f} [{cit['auprc_ci_lo']:.3f}, {cit['auprc_ci_hi']:.3f}]",
            "BCE": round(ct["bce"], 4), "ECE": round(ct["ece"], 4),
            "BalAcc": round(tt["balanced_acc"], 4),
            "Sens": round(tt["sensitivity"], 4), "Spec": round(tt["specificity"], 4),
            "F1": round(tt["f1_active"], 4), "NPV": round(tt["npv"], 4),
            "TP_FP_FN_TN": f"{tt['TP']}/{tt['FP']}/{tt['FN']}/{tt['TN']}",
        })

    # 5. Paired cluster bootstrap deltas: Swin-Tiny (3-Seed Ens & Seed42) Meta-LR vs all fusion baselines
    delta_rows = []
    for ref_name in ["Swin-Tiny (3-Seed Ens) | Meta-LR", "Swin-Tiny (Seed42) | Meta-LR"]:
        for cmp_name in oof_preds_all.keys():
            if cmp_name == ref_name:
                continue
            if ("Meta-LR" not in cmp_name) and ("E2E" not in cmp_name):
                continue
            do = paired_delta_test(y_oof, oof_preds_all[ref_name], oof_preds_all[cmp_name], oof_draws)
            dt = paired_delta_test(y_test, test_preds_all[ref_name], test_preds_all[cmp_name], test_draws)
            delta_rows.append({
                "Reference": ref_name, "Comparator": cmp_name,
                "OOF_dAUROC": f"{do['d_auroc']:+.4f} {do['d_auroc_ci']} (p={do['p_auroc']:.4f})",
                "OOF_dAUPRC": f"{do['d_auprc']:+.4f} {do['d_auprc_ci']} (p={do['p_auprc']:.4f})",
                "OOF_dBCE": f"{do['d_bce']:+.4f} {do['d_bce_ci']} (p={do['p_bce']:.4f})",
                "Test_dAUROC": f"{dt['d_auroc']:+.4f} {dt['d_auroc_ci']} (p={dt['p_auroc']:.4f})",
                "Test_dAUPRC": f"{dt['d_auprc']:+.4f} {dt['d_auprc_ci']} (p={dt['p_auprc']:.4f})",
                "Test_dBCE": f"{dt['d_bce']:+.4f} {dt['d_bce_ci']} (p={dt['p_bce']:.4f})",
            })

    df_oof = pd.DataFrame(oof_rows)
    df_test = pd.DataFrame(test_rows)
    df_wt = pd.DataFrame(meta_weight_rows)
    df_del = pd.DataFrame(delta_rows)

    df_oof.to_csv(os.path.join(OUT_DIR, "all_baselines_oof_summary.csv"), index=False)
    df_test.to_csv(os.path.join(OUT_DIR, "all_baselines_test_summary.csv"), index=False)
    df_wt.to_csv(os.path.join(OUT_DIR, "all_baselines_meta_weights.csv"), index=False)
    df_del.to_csv(os.path.join(OUT_DIR, "all_baselines_paired_deltas_vs_swin.csv"), index=False)

    # Save raw probability matrices for downstream plotting
    pd.DataFrame({"exam_key": oof_base["exam_key"], "patient_id": oof_base["patient_id"], "y_true": y_oof, **oof_preds_all}).to_csv(
        os.path.join(OUT_DIR, "all_baselines_oof_predictions.csv"), index=False
    )
    pd.DataFrame({"exam_key": test_base["exam_key"], "patient_id": test_base["patient_id"], "y_true": y_test, **test_preds_all}).to_csv(
        os.path.join(OUT_DIR, "all_baselines_test_predictions.csv"), index=False
    )

    md_path = os.path.join(OUT_DIR, "BASELINE_COMPARISON_SUMMARY.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Controlled Paired Baseline Comparison (77-pt OOF N=873 & 11-pt Test N=119)\n\n")
        f.write("## 1. 77-Patient Paired OOF CV (OOF Youden, B=5000 Patient-Cluster 95% CIs)\n\n")
        f.write(df_to_md(df_oof) + "\n\n")
        f.write("## 2. 11-Patient Held-Out Test (OOF-Locked Youden, B=5000 Patient-Cluster 95% CIs)\n\n")
        f.write(df_to_md(df_test) + "\n\n")
        f.write("## 3. Learned Meta-Learner Standardized Weights\n\n")
        f.write(df_to_md(df_wt) + "\n\n")
        f.write("## 4. Paired Patient-Cluster Bootstrap Hypothesis Tests vs. Swin-Tiny Meta-LR\n\n")
        f.write(df_to_md(df_del) + "\n")

    print("\n=== ALL BASELINES EVALUATION COMPLETE ===", flush=True)
    print(f"Summary saved to: {md_path}", flush=True)


if __name__ == "__main__":
    main()
