#!/usr/bin/env python3
"""
Patient-Level Cluster Bootstrap 95% CIs & Paired Delta Significance Tests.

Accounts for repeated longitudinal exams per patient (e.g., 873 exams across 77 patients)
by resampling patients with replacement (cluster bootstrap, B=5000) and including all
exams belonging to each sampled patient.

Also outputs exam-per-patient distribution statistics for manuscript / reviewer reporting.

Usage:
  python stacking/cluster_bootstrap_eval.py \
      --oof_csv outputs/meta_stacking_stage3/ens_3seed/all_models_oof_predictions.csv \
      --out_dir outputs/meta_stacking_stage3/ens_3seed/bootstrap_B5000 \
      --n_boot 5000 --seed 42
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
)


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


def eval_all_metrics(y: np.ndarray, p: np.ndarray) -> tuple:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return (
        float(roc_auc_score(y, pc)),
        float(average_precision_score(y, pc)),
        float(log_loss(y, pc)),
        float(brier_score_loss(y, pc)),
        float(compute_ece(y, pc, 10)),
    )


def exam_per_patient_stats(df: pd.DataFrame) -> dict:
    counts = df.groupby("patient_id").size()
    pos_pts = df.groupby("patient_id")["y_true"].max()
    pos_counts = df.groupby("patient_id")["y_true"].sum()
    return {
        "n_exams": int(len(df)),
        "n_patients": int(len(counts)),
        "n_active_exams": int(df["y_true"].sum()),
        "active_exam_rate": float(df["y_true"].mean()),
        "n_patients_with_any_active": int(pos_pts.sum()),
        "n_patients_all_inactive": int((pos_pts == 0).sum()),
        "n_patients_mixed_status": int(((pos_counts > 0) & (pos_counts < counts)).sum()),
        "exams_per_patient_mean": float(counts.mean()),
        "exams_per_patient_sd": float(counts.std(ddof=1)),
        "exams_per_patient_median": float(counts.median()),
        "exams_per_patient_iqr": [float(counts.quantile(0.25)), float(counts.quantile(0.75))],
        "exams_per_patient_min": int(counts.min()),
        "exams_per_patient_max": int(counts.max()),
    }


def run_cluster_bootstrap(df: pd.DataFrame, model_cols: list, pairs: list, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_all = df["y_true"].to_numpy(dtype=int)
    prob_mat = {m: df[f"prob_{m}"].to_numpy(dtype=np.float64) for m in model_cols}

    # Pre-index exam rows per patient for fast cluster resampling
    pat_ids = df["patient_id"].unique()
    pat_to_idx = [np.flatnonzero(df["patient_id"].to_numpy() == pid) for pid in pat_ids]
    n_pats = len(pat_ids)

    metric_names = ["auroc", "auprc", "bce", "brier", "ece"]
    point_est = {m: dict(zip(metric_names, eval_all_metrics(y_all, prob_mat[m]))) for m in model_cols}

    boot_vals = {m: np.empty((n_boot, len(metric_names)), dtype=np.float64) for m in model_cols}

    b = 0
    skipped = 0
    while b < n_boot:
        sampled_pats = rng.integers(0, n_pats, size=n_pats)
        idx = np.concatenate([pat_to_idx[p] for p in sampled_pats])
        yb = y_all[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        for m in model_cols:
            boot_vals[m][b] = eval_all_metrics(yb, prob_mat[m][idx])
        b += 1

    # Summarize per-model 95% CIs
    model_rows = []
    for m in model_cols:
        row = {"model": m}
        for j, mname in enumerate(metric_names):
            arr = boot_vals[m][:, j]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            row[mname] = point_est[m][mname]
            row[f"{mname}_ci_lo"] = float(lo)
            row[f"{mname}_ci_hi"] = float(hi)
            row[f"{mname}_boot_sd"] = float(arr.std(ddof=1))
        model_rows.append(row)
    model_df = pd.DataFrame(model_rows)

    # Summarize paired deltas (model_a - model_b) with two-sided bootstrap p-value
    delta_rows = []
    for ma, mb in pairs:
        if ma not in boot_vals or mb not in boot_vals:
            continue
        for j, mname in enumerate(metric_names):
            pt_delta = point_est[ma][mname] - point_est[mb][mname]
            d_arr = boot_vals[ma][:, j] - boot_vals[mb][:, j]
            lo, hi = np.percentile(d_arr, [2.5, 97.5])
            # Two-sided bootstrap p-value: 2 * min(P(delta <= 0), P(delta >= 0))
            p_le = float(np.mean(d_arr <= 0.0))
            p_ge = float(np.mean(d_arr >= 0.0))
            p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
            # Direction: higher better for auroc/auprc; lower better for bce/brier/ece
            better = (pt_delta > 0) if mname in ("auroc", "auprc") else (pt_delta < 0)
            sig = (lo > 0.0) or (hi < 0.0)
            delta_rows.append({
                "comparison": f"{ma} - {mb}",
                "metric": mname,
                "delta": float(pt_delta),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "p_two_sided": p_two,
                "favors_first": bool(better),
                "ci_excludes_zero": bool(sig),
            })
    delta_df = pd.DataFrame(delta_rows)
    return model_df, delta_df, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.oof_csv)
    model_cols = [c.replace("prob_", "") for c in df.columns if c.startswith("prob_")]

    pairs = [
        ("MetaLR_3Mod_Calib", "OCT0"),
        ("MetaLR_3Mod_Calib", "OCT1"),
        ("MetaLR_3Mod_Calib", "OCTA3"),
        ("MetaLR_3Mod_Calib", "MetaLR_OCT0_OCT1"),
        ("MetaLR_3Mod_Calib", "MetaLR_OCT0_OCTA3"),
        ("MetaLR_3Mod_Calib", "EqAvg_3Mod"),
        ("MetaLR_3Mod_Calib", "MetaLR_3Mod_Balanced"),
        ("MetaLR_OCT0_OCT1",  "OCT0"),
        ("MetaLR_OCT0_OCTA3", "OCT0"),
        ("OCT0",              "OCT1"),
        ("OCT0",              "OCTA3"),
        ("OCT1",              "OCTA3"),
    ]

    pat_stats = exam_per_patient_stats(df)
    model_df, delta_df, skipped = run_cluster_bootstrap(df, model_cols, pairs, n_boot=args.n_boot, seed=args.seed)

    model_df.to_csv(os.path.join(args.out_dir, "cluster_bootstrap_models_ci.csv"), index=False)
    delta_df.to_csv(os.path.join(args.out_dir, "cluster_bootstrap_paired_deltas.csv"), index=False)
    with open(os.path.join(args.out_dir, "patient_cluster_stats.json"), "w") as f:
        json.dump({**pat_stats, "n_boot": args.n_boot, "seed": args.seed, "skipped_degenerate": skipped}, f, indent=2)

    print(f"=== Patient Cluster Stats ({args.oof_csv}) ===")
    print(json.dumps(pat_stats, indent=2))

    print(f"\n=== Patient-Level Cluster Bootstrap 95% CIs (B={args.n_boot}, skipped={skipped}) ===")
    for _, r in model_df.iterrows():
        print(
            f"  {r['model']:22s} | "
            f"AUROC={r['auroc']:.4f} [{r['auroc_ci_lo']:.4f}, {r['auroc_ci_hi']:.4f}] | "
            f"AUPRC={r['auprc']:.4f} [{r['auprc_ci_lo']:.4f}, {r['auprc_ci_hi']:.4f}] | "
            f"BCE={r['bce']:.4f} [{r['bce_ci_lo']:.4f}, {r['bce_ci_hi']:.4f}] | "
            f"Brier={r['brier']:.4f} [{r['brier_ci_lo']:.4f}, {r['brier_ci_hi']:.4f}]"
        )

    print("\n=== Key Paired Deltas (AUROC, AUPRC, BCE) ===")
    key_df = delta_df[delta_df["metric"].isin(["auroc", "auprc", "bce"])]
    for _, r in key_df.iterrows():
        star = " *" if r["ci_excludes_zero"] else ""
        print(
            f"  {r['comparison']:42s} | {r['metric']:5s} "
            f"delta={r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p={r['p_two_sided']:.4f}{star}"
        )


if __name__ == "__main__":
    main()
