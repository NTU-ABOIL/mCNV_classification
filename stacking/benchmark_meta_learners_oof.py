#!/usr/bin/env python3
"""
77-Patient Nested 5-Fold Outer OOF CV Benchmark of Meta-Learner Architectures.

Strictly OOF-only (ZERO test set access).
Evaluates all candidates on identical patient-disjoint folds (fold_id 1..5) from ens_3seed
locked Stage 3 base models, reporting:
  - AUROC, AUPRC, BCE (NLL), Brier, ECE
  - Spec @ Sens>=85%, Spec @ Sens>=90%, Sens @ Spec>=85%, Sens @ Spec>=90%
  - OOF Spec at Patient-Bootstrap 95%-LB Sens>=92% (B=2000)

Output -> /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/ens_3seed/meta_learner_oof_ablation.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from scipy.optimize import minimize

from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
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
OOF_ROOT = os.path.join(PROJECT_ROOT, "outputs", "oof_predictions", "swin_tiny")
OUT_CSV = os.path.join(PROJECT_ROOT, "outputs", "meta_stacking_stage3", "ens_3seed", "meta_learner_oof_ablation.csv")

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

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def load_full_oof_features() -> pd.DataFrame:
    base = None
    for mod in ["OCT0", "OCT1", "OCTA3"]:
        dfs = []
        for s in [42, 100, 2026]:
            d = pd.read_csv(os.path.join(OOF_ROOT, mod, LOCKED_RUNS[mod][s], "all_folds_oof.csv"))
            if "split_set" in d.columns:
                d = d[d["split_set"] == "train_valid"].copy()
            d = d.sort_values("exam_key").reset_index(drop=True)
            dfs.append(d)
        if base is None:
            base = dfs[0][["exam_key", "patient_id", "fold_id", "y_true"]].copy()
        mat = np.vstack([d["logit_calib"].to_numpy(dtype=np.float64) for d in dfs])
        m = mod.lower()
        base[f"{m}_z"] = mat.mean(axis=0)
        base[f"{m}_sd"] = mat.std(axis=0, ddof=1)

    Z = base[["oct0_z", "oct1_z", "octa3_z"]].to_numpy()
    base["max_z"] = Z.max(axis=1)
    base["min_z"] = Z.min(axis=1)
    base["std_z"] = Z.std(axis=1, ddof=1)
    base["max_bscan_z"] = np.maximum(base["oct0_z"], base["oct1_z"])
    base["z0_x_z1"] = base["oct0_z"] * base["oct1_z"]
    base["z0_x_z3"] = base["oct0_z"] * base["octa3_z"]
    return base


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n, ece = len(y), 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def spec_at_sens(y: np.ndarray, p: np.ndarray, target: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.where(tpr >= target)[0]
    return float(1.0 - fpr[idx[np.argmin(fpr[idx])]])


def sens_at_spec(y: np.ndarray, p: np.ndarray, target: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    spec = 1.0 - fpr
    idx = np.where(spec >= target)[0]
    return float(tpr[idx[np.argmax(tpr[idx])]])


def precompute_boot_draws(df: pd.DataFrame, B: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    y = df["y_true"].to_numpy(dtype=int)
    pats = df["patient_id"].to_numpy()
    up = np.unique(pats)
    p2i = [np.flatnonzero(pats == pid) for pid in up]
    draws = []
    while len(draws) < B:
        idx = np.concatenate([p2i[k] for k in rng.integers(0, len(up), size=len(up))])
        if y[idx].sum() > 0:
            draws.append(idx)
    return draws


def spec_at_boot95_sens92(y: np.ndarray, p: np.ndarray, draws: list) -> tuple:
    pos_p = np.sort(np.unique(p[y == 1]))
    grid = np.unique(np.concatenate([pos_p, np.linspace(0.005, 0.30, 591)]))
    b_probs = [np.sort(p[idx][y[idx] == 1]) for idx in draws]
    b_cnt = np.array([len(a) for a in b_probs], dtype=np.float64)
    B = len(draws)

    def lb(thr):
        s = np.empty(B)
        for i in range(B):
            a = b_probs[i]
            s[i] = (len(a) - np.searchsorted(a, thr, side="left")) / b_cnt[i]
        return float(np.percentile(s, 2.5))

    lo, hi, best = 0, len(grid) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if lb(float(grid[mid])) >= 0.92:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    thr = float(grid[best])
    return float((p[y == 0] < thr).mean()), float((p[y == 1] >= thr).mean()), thr


def fit_predict_lr(X_tr, y_tr, g_tr, X_va, sample_weight_mode=None, use_spline=False):
    # Compute patient-level sample weights on training split ONLY
    def make_sw(g_arr):
        if sample_weight_mode is None:
            return None
        s = pd.Series(g_arr)
        cnt = s.map(s.value_counts()).to_numpy(dtype=np.float64)
        if sample_weight_mode == "inv":
            w = 1.0 / cnt
        elif sample_weight_mode == "inv_sqrt":
            w = 1.0 / np.sqrt(cnt)
        else:
            raise ValueError(sample_weight_mode)
        return w * (len(w) / w.sum())

    sgkf = StratifiedGroupKFold(n_splits=4)
    best_C, best_loss = 0.3, 1e9
    for c in C_GRID:
        losses = []
        for ti, vi in sgkf.split(X_tr, y_tr, g_tr):
            steps = []
            if use_spline:
                steps.append(("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)))
            steps.append(("scaler", StandardScaler()))
            steps.append(("lr", LogisticRegression(C=c, solver="lbfgs", max_iter=2000)))
            pipe = Pipeline(steps)
            sw = make_sw(g_tr[ti])
            fit_kw = {"lr__sample_weight": sw} if sw is not None else {}
            pipe.fit(X_tr[ti], y_tr[ti], **fit_kw)
            pv = np.clip(pipe.predict_proba(X_tr[vi])[:, 1], 1e-7, 1.0 - 1e-7)
            losses.append(log_loss(y_tr[vi], pv))
        m_loss = float(np.mean(losses))
        if m_loss < best_loss:
            best_loss, best_C = m_loss, c

    steps = []
    if use_spline:
        steps.append(("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)))
    steps.append(("scaler", StandardScaler()))
    steps.append(("lr", LogisticRegression(C=best_C, solver="lbfgs", max_iter=2000)))
    pipe = Pipeline(steps)
    sw_all = make_sw(g_tr)
    fit_kw = {"lr__sample_weight": sw_all} if sw_all is not None else {}
    pipe.fit(X_tr, y_tr, **fit_kw)
    return pipe.predict_proba(X_va)[:, 1]


def fit_predict_bagged_lr(X_tr, y_tr, g_tr, X_va, n_bags=100, seed=42):
    rng = np.random.default_rng(seed)
    up = np.unique(g_tr)
    p2i = [np.flatnonzero(g_tr == pid) for pid in up]
    preds = []
    for _ in range(n_bags):
        idx = np.concatenate([p2i[k] for k in rng.integers(0, len(up), size=len(up))])
        if y_tr[idx].min() == y_tr[idx].max():
            continue
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.3, solver="lbfgs", max_iter=1000)),
        ])
        pipe.fit(X_tr[idx], y_tr[idx])
        preds.append(pipe.predict_proba(X_va)[:, 1])
    return np.mean(preds, axis=0)


def fit_predict_nonneg_pool(Z_tr, y_tr, Z_va, l2=0.05):
    # w >= 0, sigmoid(w0*z0 + w1*z1 + w2*z2 + b) with mild L2 toward equal weights
    def loss_fn(params):
        w = params[:3]
        b = params[3]
        logits = Z_tr @ w + b
        p = np.clip(sigmoid(logits), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))
        reg = 0.5 * l2 * np.sum((w - 1.0 / 3.0) ** 2)
        return nll + reg

    res = minimize(
        loss_fn,
        x0=np.array([0.5, 0.3, 0.2, 0.0]),
        bounds=[(0.0, 5.0), (0.0, 5.0), (0.0, 5.0), (-5.0, 5.0)],
        method="L-BFGS-B",
    )
    w, b = res.x[:3], res.x[3]
    return sigmoid(Z_va @ w + b)


def fit_predict_noisy_or(Z_tr, y_tr, Z_va, l2=0.02):
    # P(y=1) = 1 - prod_m (1 - sigmoid(a_m * z_m + b_m)), a_m >= 0
    def pred_fn(Z, params):
        a = params[:3]
        b = params[3:6]
        pm = sigmoid(Z * a[None, :] + b[None, :])
        p = 1.0 - np.prod(1.0 - pm, axis=1)
        return np.clip(p, 1e-7, 1.0 - 1e-7)

    def loss_fn(params):
        p = pred_fn(Z_tr, params)
        nll = -np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))
        reg = 0.5 * l2 * (np.sum((params[:3] - 0.5) ** 2) + np.sum((params[3:6] + 1.0) ** 2))
        return nll + reg

    res = minimize(
        loss_fn,
        x0=np.array([0.8, 0.5, 0.3, -1.0, -1.5, -2.0]),
        bounds=[(0.0, 5.0)] * 3 + [(-8.0, 3.0)] * 3,
        method="L-BFGS-B",
    )
    return pred_fn(Z_va, res.x)


def fit_predict_hgb(X_tr, y_tr, g_tr, X_va):
    sgkf = StratifiedGroupKFold(n_splits=4)
    best_cfg, best_loss = (2, 40, 10.0), 1e9
    for md in [1, 2]:
        for msl in [25, 45]:
            for l2 in [5.0, 20.0]:
                losses = []
                for ti, vi in sgkf.split(X_tr, y_tr, g_tr):
                    clf = HistGradientBoostingClassifier(
                        max_iter=80, learning_rate=0.05, max_depth=md,
                        min_samples_leaf=msl, l2_regularization=l2, random_state=42
                    )
                    clf.fit(X_tr[ti], y_tr[ti])
                    pv = np.clip(clf.predict_proba(X_tr[vi])[:, 1], 1e-7, 1.0 - 1e-7)
                    losses.append(log_loss(y_tr[vi], pv))
                ml = float(np.mean(losses))
                if ml < best_loss:
                    best_loss, best_cfg = ml, (md, msl, l2)
    md, msl, l2 = best_cfg
    clf = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.05, max_depth=md,
        min_samples_leaf=msl, l2_regularization=l2, random_state=42
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1]


def main():
    df = load_full_oof_features()
    y = df["y_true"].to_numpy(dtype=int)
    g = df["patient_id"].to_numpy()
    folds = df["fold_id"].to_numpy(dtype=int)
    draws = precompute_boot_draws(df, B=2000, seed=42)

    Z3 = df[["oct0_z", "oct1_z", "octa3_z"]].to_numpy()
    Z_softor = df[["oct0_z", "oct1_z", "octa3_z", "max_z"]].to_numpy()
    Z_softor_full = df[["oct0_z", "oct1_z", "octa3_z", "max_z", "std_z", "oct0_sd", "oct1_sd", "octa3_sd"]].to_numpy()
    Z_interact = df[["oct0_z", "oct1_z", "octa3_z", "z0_x_z1", "z0_x_z3"]].to_numpy()

    oof_preds = {
        "OCT0 (single ref)":    sigmoid(df["oct0_z"].to_numpy()),
        "EqAvg_3Mod (0-param)": sigmoid(Z3.mean(axis=1)),
    }

    runners = {
        "MetaLR_3Mod_Calib (baseline)": lambda tr, va: fit_predict_lr(Z3[tr], y[tr], g[tr], Z3[va]),
        "MetaLR_PatWt_InvSqrt":         lambda tr, va: fit_predict_lr(Z3[tr], y[tr], g[tr], Z3[va], sample_weight_mode="inv_sqrt"),
        "MetaLR_PatWt_Inv":             lambda tr, va: fit_predict_lr(Z3[tr], y[tr], g[tr], Z3[va], sample_weight_mode="inv"),
        "MetaLR_SoftOR_Max":            lambda tr, va: fit_predict_lr(Z_softor[tr], y[tr], g[tr], Z_softor[va]),
        "MetaLR_SoftOR_Max+Uncert":     lambda tr, va: fit_predict_lr(Z_softor_full[tr], y[tr], g[tr], Z_softor_full[va]),
        "MetaLR_Interactions":          lambda tr, va: fit_predict_lr(Z_interact[tr], y[tr], g[tr], Z_interact[va]),
        "NonNeg_ConvexPool":            lambda tr, va: fit_predict_nonneg_pool(Z3[tr], y[tr], Z3[va]),
        "NoisyOR_Calib":                lambda tr, va: fit_predict_noisy_or(Z3[tr], y[tr], Z3[va]),
        "Spline_GAM_LR":                lambda tr, va: fit_predict_lr(Z3[tr], y[tr], g[tr], Z3[va], use_spline=True),
        "Bagged_MetaLR_100":            lambda tr, va: fit_predict_bagged_lr(Z3[tr], y[tr], g[tr], Z3[va], n_bags=100),
        "Shallow_HGB (depth<=2)":       lambda tr, va: fit_predict_hgb(Z3[tr], y[tr], g[tr], Z3[va]),
    }

    for name, fn in runners.items():
        p = np.zeros(len(df), dtype=np.float64)
        for k in sorted(np.unique(folds)):
            tr, va = (folds != k), (folds == k)
            p[va] = fn(tr, va)
        oof_preds[name] = p

    rows = []
    for name, p in oof_preds.items():
        pc = np.clip(p, 1e-7, 1.0 - 1e-7)
        sp_b95, se_b95, thr_b95 = spec_at_boot95_sens92(y, pc, draws)
        rows.append({
            "model": name,
            "auroc": roc_auc_score(y, pc),
            "auprc": average_precision_score(y, pc),
            "bce": log_loss(y, pc),
            "brier": brier_score_loss(y, pc),
            "ece": compute_ece(y, pc),
            "spec@S85": spec_at_sens(y, pc, 0.85),
            "spec@S90": spec_at_sens(y, pc, 0.90),
            "spec@B95_S92": sp_b95,
            "sens@Sp85": sens_at_spec(y, pc, 0.85),
            "sens@Sp90": sens_at_spec(y, pc, 0.90),
        })

    res = pd.DataFrame(rows).sort_values("bce")
    res.to_csv(OUT_CSV, index=False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("=== 77-PATIENT NESTED OOF CV META-LEARNER BENCHMARK (ens_3seed, ZERO TEST ACCESS) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
