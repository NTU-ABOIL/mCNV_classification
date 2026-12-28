#!/usr/bin/env python3
"""
Leakage-free Patient-Grouped OOF Meta-Learner Stacking (Stage 3 Locked Models).

Builds OOF meta-datasets for:
  1. single_seed42  : calibrated OOF logits (logit_calib) from seed=42 locked models
  2. ens_3seed      : calibrated OOF logits averaged across seeds {42, 100, 2026}

Evaluates strict patient-disjoint 5-fold outer CV (using manifest fold_id 1..5):
  - Within each outer training split (fold_id != k), selects L2 regularization C
    via inner patient-grouped StratifiedGroupKFold (4 splits, grouped by patient_id)
    using neg_log_loss (calibrated probability quality).
  - Predicts out-of-fold probability on outer fold k (zero patient leakage).
  - Compares single modalities (OCT0, OCT1, OCTA3), 2-modality stacks, and
    3-modality stacks:
      * MetaLR_Unweighted (StandardScaler -> LogisticRegression L2, class_weight=None)  [primary, calibrated]
      * MetaLR_Balanced   (StandardScaler -> LogisticRegression L2, class_weight='balanced') [legacy comparison]
      * EqualLogitAvg     (simple mean of calibrated logits -> sigmoid, zero fitted params)
  - Fits final full-OOF refit models (saved as .pkl + coefficients + config JSON)
    WITHOUT touching the held-out test set.

Outputs -> /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/<mode>/
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
)

PROJECT_ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
OOF_ROOT = os.path.join(PROJECT_ROOT, "outputs", "oof_predictions", "swin_tiny")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "meta_stacking_stage3")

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

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        nb = int(mask.sum())
        if nb > 0:
            ece += (nb / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def calc_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "auroc": float(roc_auc_score(y_true, p)),
        "auprc": float(average_precision_score(y_true, p)),
        "bce":   float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "ece":   float(compute_ece(y_true, p, n_bins=10)),
    }


def load_modality_oof(modality: str, seeds: list) -> pd.DataFrame:
    dfs = []
    for s in seeds:
        path = os.path.join(OOF_ROOT, modality, LOCKED_RUNS[modality][s], "all_folds_oof.csv")
        df = pd.read_csv(path)
        if "split_set" in df.columns:
            df = df[df["split_set"] == "train_valid"].copy()
        df = df.sort_values("exam_key").reset_index(drop=True)
        dfs.append(df)

    base = dfs[0][["exam_key", "patient_id", "fold_id", "y_true"]].copy()
    for d in dfs[1:]:
        assert (d["exam_key"].values == base["exam_key"].values).all()
        assert (d["y_true"].values == base["y_true"].values).all()
        assert (d["fold_id"].values == base["fold_id"].values).all()

    logit_avg = np.mean([d["logit_calib"].to_numpy(dtype=np.float64) for d in dfs], axis=0)
    prob_from_logit = sigmoid(logit_avg)
    prob_avg = np.mean([d["prob_calib"].to_numpy(dtype=np.float64) for d in dfs], axis=0)

    m = modality.lower()
    base[f"{m}_logit"] = logit_avg
    base[f"{m}_prob"] = prob_from_logit
    base[f"{m}_prob_avg"] = prob_avg
    return base


def build_meta_table(seeds: list) -> pd.DataFrame:
    d0 = load_modality_oof("OCT0", seeds)
    d1 = load_modality_oof("OCT1", seeds)
    d3 = load_modality_oof("OCTA3", seeds)
    df = d0.merge(
        d1[["exam_key", "oct1_logit", "oct1_prob", "oct1_prob_avg"]],
        on="exam_key", how="inner"
    ).merge(
        d3[["exam_key", "octa3_logit", "octa3_prob", "octa3_prob_avg"]],
        on="exam_key", how="inner"
    )
    assert len(df) == 873, f"Expected 873 paired exams, got {len(df)}"
    # Verify strict patient disjointness across folds
    assert (df.groupby("patient_id")["fold_id"].nunique() == 1).all(), "Patient spans >1 fold!"
    return df.sort_values("exam_key").reset_index(drop=True)


def select_best_C(X_tr, y_tr, g_tr, class_weight=None, criterion="neg_log_loss") -> tuple:
    sgkf = StratifiedGroupKFold(n_splits=4)
    c_scores = {}
    for c in C_GRID:
        fold_vals = []
        for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=c, class_weight=class_weight, solver="lbfgs", max_iter=2000)),
            ])
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            p_va = np.clip(pipe.predict_proba(X_tr[va_i])[:, 1], 1e-7, 1.0 - 1e-7)
            if criterion == "neg_log_loss":
                fold_vals.append(-float(log_loss(y_tr[va_i], p_va)))
            else:
                fold_vals.append(float(roc_auc_score(y_tr[va_i], p_va)))
        c_scores[c] = float(np.mean(fold_vals))
    best_C = max(c_scores, key=lambda c: c_scores[c])
    return best_C, c_scores


def run_outer_oof_lr(df: pd.DataFrame, feat_cols: list, class_weight=None, criterion="neg_log_loss") -> dict:
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["y_true"].to_numpy(dtype=int)
    g = df["patient_id"].to_numpy()
    folds = df["fold_id"].to_numpy(dtype=int)

    oof_prob = np.zeros(len(df), dtype=np.float64)
    oof_logit = np.zeros(len(df), dtype=np.float64)
    outer_Cs = []
    outer_weights = []

    for k in sorted(np.unique(folds)):
        tr_m = folds != k
        va_m = folds == k
        # Verify zero patient overlap between outer train and outer val
        assert len(set(g[tr_m]) & set(g[va_m])) == 0

        best_C, _ = select_best_C(X[tr_m], y[tr_m], g[tr_m], class_weight=class_weight, criterion=criterion)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=best_C, class_weight=class_weight, solver="lbfgs", max_iter=2000)),
        ])
        pipe.fit(X[tr_m], y[tr_m])
        oof_prob[va_m] = pipe.predict_proba(X[va_m])[:, 1]
        oof_logit[va_m] = pipe.decision_function(X[va_m])
        outer_Cs.append(float(best_C))
        lr_step = pipe.named_steps["lr"]
        outer_weights.append({
            "fold": int(k),
            "C": float(best_C),
            "weights": {c: float(w) for c, w in zip(feat_cols, lr_step.coef_[0])},
            "intercept": float(lr_step.intercept_[0]),
        })

    # Final refit on all 873 OOF exams (using 5-fold patient-grouped CV for C)
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    c_scores_full = {}
    for c in C_GRID:
        vals = []
        for tr_i, va_i in sgkf5.split(X, y, g):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=c, class_weight=class_weight, solver="lbfgs", max_iter=2000)),
            ])
            pipe.fit(X[tr_i], y[tr_i])
            p_va = np.clip(pipe.predict_proba(X[va_i])[:, 1], 1e-7, 1.0 - 1e-7)
            vals.append(-float(log_loss(y[va_i], p_va)) if criterion == "neg_log_loss" else float(roc_auc_score(y[va_i], p_va)))
        c_scores_full[c] = float(np.mean(vals))
    final_C = max(c_scores_full, key=lambda c: c_scores_full[c])

    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=final_C, class_weight=class_weight, solver="lbfgs", max_iter=2000)),
    ])
    final_pipe.fit(X, y)
    lr_final = final_pipe.named_steps["lr"]
    sc_final = final_pipe.named_steps["scaler"]

    return {
        "oof_prob": oof_prob,
        "oof_logit": oof_logit,
        "metrics": calc_metrics(y, oof_prob),
        "outer_folds": outer_weights,
        "final_C": float(final_C),
        "final_weights_std": {c: float(w) for c, w in zip(feat_cols, lr_final.coef_[0])},
        "final_intercept": float(lr_final.intercept_[0]),
        "final_scaler_mean": {c: float(m) for c, m in zip(feat_cols, sc_final.mean_)},
        "final_scaler_scale": {c: float(s) for c, s in zip(feat_cols, sc_final.scale_)},
        "final_pipe": final_pipe,
        "c_scores_full": {str(k): v for k, v in c_scores_full.items()},
    }


def run_mode(mode_name: str, seeds: list):
    out_dir = os.path.join(OUT_ROOT, mode_name)
    os.makedirs(out_dir, exist_ok=True)
    df = build_meta_table(seeds)
    y = df["y_true"].to_numpy(dtype=int)

    # Save clean meta_train_oof.csv (compatible with downstream tools)
    meta_export = df[["exam_key", "patient_id", "fold_id", "y_true", "oct0_logit", "oct1_logit", "octa3_logit"]].rename(
        columns={"oct0_logit": "oct0_feat", "oct1_logit": "oct1_feat", "octa3_logit": "octa3_feat"}
    )
    meta_export.to_csv(os.path.join(out_dir, "meta_train_oof.csv"), index=False)

    preds = df[["exam_key", "patient_id", "fold_id", "y_true"]].copy()
    # Single modalities (calibrated)
    preds["prob_OCT0"] = df["oct0_prob"]
    preds["prob_OCT1"] = df["oct1_prob"]
    preds["prob_OCTA3"] = df["octa3_prob"]

    # Zero-parameter equal-logit averages
    preds["prob_EqAvg_OCT0_OCT1"] = sigmoid(df[["oct0_logit", "oct1_logit"]].mean(axis=1).to_numpy())
    preds["prob_EqAvg_3Mod"] = sigmoid(df[["oct0_logit", "oct1_logit", "octa3_logit"]].mean(axis=1).to_numpy())

    # Outer patient-grouped OOF Meta-LR models
    configs = [
        ("MetaLR_OCT0_OCT1",       ["oct0_logit", "oct1_logit"],                 None,       "neg_log_loss"),
        ("MetaLR_OCT0_OCTA3",      ["oct0_logit", "octa3_logit"],                None,       "neg_log_loss"),
        ("MetaLR_OCT1_OCTA3",      ["oct1_logit", "octa3_logit"],                None,       "neg_log_loss"),
        ("MetaLR_3Mod_Calib",      ["oct0_logit", "oct1_logit", "octa3_logit"],  None,       "neg_log_loss"),
        ("MetaLR_3Mod_Calib_AUC",  ["oct0_logit", "oct1_logit", "octa3_logit"],  None,       "roc_auc"),
        ("MetaLR_3Mod_Balanced",   ["oct0_logit", "oct1_logit", "octa3_logit"],  "balanced", "roc_auc"),
    ]

    meta_details = {}
    for name, cols, cw, crit in configs:
        res = run_outer_oof_lr(df, cols, class_weight=cw, criterion=crit)
        preds[f"prob_{name}"] = res["oof_prob"]
        # Save model pickle for primary 3-mod models
        if "3Mod" in name or name == "MetaLR_OCT0_OCT1":
            joblib.dump(res["final_pipe"], os.path.join(out_dir, f"{name}_model.pkl"))
        meta_details[name] = {k: v for k, v in res.items() if k not in ("oof_prob", "oof_logit", "final_pipe")}

    preds.to_csv(os.path.join(out_dir, "all_models_oof_predictions.csv"), index=False)

    # Summary table
    summary_rows = []
    for col in [c for c in preds.columns if c.startswith("prob_")]:
        mname = col.replace("prob_", "")
        met = calc_metrics(y, preds[col].to_numpy())
        summary_rows.append({"mode": mode_name, "model": mname, **met})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "oof_stacking_summary.csv"), index=False)

    provenance = {
        "mode": mode_name,
        "seeds": seeds,
        "locked_runs": {m: {str(s): LOCKED_RUNS[m][s] for s in seeds} for m in ["OCT0", "OCT1", "OCTA3"]},
        "n_exams": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "n_active": int((y == 1).sum()),
        "n_inactive": int((y == 0).sum()),
        "meta_models": meta_details,
    }
    with open(os.path.join(out_dir, "stacking_provenance.json"), "w") as f:
        json.dump(provenance, f, indent=2)

    print(f"\n==================== {mode_name} (seeds={seeds}) ====================")
    print(summary_df.drop(columns=["mode"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for mname in ["MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced", "MetaLR_OCT0_OCT1"]:
        d = meta_details[mname]
        print(f"  [{mname}] final_C={d['final_C']} | std_weights={d['final_weights_std']} | intercept={d['final_intercept']:+.4f}")
        print(f"    outer fold Cs: {[f['C'] for f in d['outer_folds']]}")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    run_mode("single_seed42", [42])
    run_mode("ens_3seed", [42, 100, 2026])


if __name__ == "__main__":
    main()
