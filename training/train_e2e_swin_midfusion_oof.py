#!/usr/bin/env python3
"""
End-to-End 3-Branch Swin-Tiny Mid-Level Cross-Attention + Concatenation Fusion Baseline.

Trained on the EXACT SAME patient-grouped 5-fold paired split
(master_manifest_paired_5fold.csv: 77 pts / 873 OOF paired exams; 11 pts / 119 test exams)
with identical Symmetric Focal BCE (gamma=2.0, alpha=[0.5,0.5]), NoWS, augmentations,
LLRD_FULL, early stopping (val_auc - 0.25*val_bce), and per-fold temperature scaling T*.

Architecture:
  - 3 independent ImageNet-pretrained Swin-Tiny encoders (OCT0, OCT1, OCTA3), each
    producing a 768-d semantic embedding.
  - Learnable modality embeddings + Multi-Head Cross-Modality Self-Attention (8 heads)
    + residual FFN over the 3 modality tokens [B, 3, 768].
  - Feature concatenation [B, 2304] -> Dropout(0.3) -> Linear(2304,256) -> GELU ->
    Dropout(0.2) -> Linear(256,1).
"""

import os
import sys
import json
import math
import time
import random
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit as sigmoid

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

PROJECT_ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MANIFEST_DEFAULT = os.path.join(
    PROJECT_ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv"
)
CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints", "e2e_swin_midfusion")
TRAIN_OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "training", "e2e_swin_midfusion")
OOF_OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "oof_predictions", "e2e_swin_midfusion")
COMPARE_OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "baseline_comparison_paired")

IMG_SIZE = 224
NUM_FOLDS = 5


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairedThreeModDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.p0 = self.df["oct0_image_path"].astype(str).tolist()
        self.p1 = self.df["oct1_image_path"].astype(str).tolist()
        self.pa = self.df["octa3_image_path"].astype(str).tolist()
        self.y = self.df["y_true"].astype(int).to_numpy(dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        i0 = Image.open(self.p0[idx]).convert("RGB")
        i1 = Image.open(self.p1[idx]).convert("RGB")
        ia = Image.open(self.pa[idx]).convert("RGB")
        if self.transform is not None:
            i0 = self.transform(i0)
            i1 = self.transform(i1)
            ia = self.transform(ia)
        return i0, i1, ia, int(self.y[idx])


class FocalBCELoss(nn.Module):
    def __init__(self, alpha_neg: float = 0.5, alpha_pos: float = 0.5, gamma: float = 2.0):
        super().__init__()
        self.alpha_neg = alpha_neg
        self.alpha_pos = alpha_pos
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        t = targets.view(-1, 1).float()
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        alpha_t = t * self.alpha_pos + (1.0 - t) * self.alpha_neg
        pt = torch.exp(-bce)
        focal = (1.0 - pt).clamp_min(1e-7).pow(self.gamma)
        return (alpha_t * focal * bce).mean()


class SwinThreeBranchCrossAttnFusion(nn.Module):
    def __init__(self, pretrained: bool = True, drop_rate: float = 0.2, drop_path_rate: float = 0.1):
        super().__init__()
        self.enc_oct0 = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0,
            drop_rate=drop_rate, drop_path_rate=drop_path_rate,
        )
        self.enc_oct1 = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0,
            drop_rate=drop_rate, drop_path_rate=drop_path_rate,
        )
        self.enc_octa3 = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0,
            drop_rate=drop_rate, drop_path_rate=drop_path_rate,
        )
        dim = self.enc_oct0.num_features  # 768
        self.mod_embed = nn.Parameter(torch.zeros(1, 3, dim))
        nn.init.trunc_normal_(self.mod_embed, std=0.02)

        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=8, dropout=drop_rate, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(dim * 2, dim),
            nn.Dropout(drop_rate),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.3),
            nn.Linear(dim * 3, 256),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 1),
        )

    def forward(self, x0: torch.Tensor, x1: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
        f0 = self.enc_oct0(x0)  # [B, 768]
        f1 = self.enc_oct1(x1)
        fa = self.enc_octa3(xa)
        tokens = torch.stack([f0, f1, fa], dim=1) + self.mod_embed  # [B, 3, 768]

        h = self.norm1(tokens)
        attn_out, _ = self.cross_attn(h, h, h, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        fused = tokens.reshape(tokens.size(0), -1)  # [B, 2304]
        return self.head(fused)  # [B, 1]


def swin_sub_layer_id(sub_name: str) -> int:
    if sub_name.startswith("patch_embed"):
        return 0
    if sub_name.startswith("layers.0"):
        return 1
    if sub_name.startswith("layers.1"):
        return 2
    if sub_name.startswith("layers.2"):
        return 3
    if sub_name.startswith("layers.3"):
        return 4
    if sub_name.startswith("norm"):
        return 5
    return 0


def build_llrd_optimizer(model: nn.Module, lr: float, wd: float, backbone_lr_mult: float, llrd_decay: float):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_backbone = name.startswith(("enc_oct0.", "enc_oct1.", "enc_octa3."))
        if not is_backbone:
            pg_lr = lr
        else:
            sub = name.split(".", 1)[1]
            lid = swin_sub_layer_id(sub)
            pg_lr = lr * backbone_lr_mult * (llrd_decay ** (5 - lid))
        no_wd = name.endswith(".bias") or p.ndim == 1 or ("norm" in name.lower()) or ("mod_embed" in name)
        pg_wd = 0.0 if no_wd else wd
        key = (pg_lr, pg_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": pg_lr, "weight_decay": pg_wd}
        groups[key]["params"].append(p)
    return optim.AdamW(list(groups.values()))


def build_warmup_cosine(optimizer, num_epochs: int, warmup_epochs: int):
    def lr_lambda(ep: int):
        if warmup_epochs > 0 and ep < warmup_epochs:
            return 0.1 + 0.9 * (ep / float(warmup_epochs))
        prog = min(max((ep - warmup_epochs) / float(max(1, num_epochs - warmup_epochs)), 0.0), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def calibrate_temperature(logits_np: np.ndarray, targets_np: np.ndarray, device: torch.device):
    logits = torch.tensor(logits_np, dtype=torch.float32, device=device).view(-1, 1)
    targets = torch.tensor(targets_np, dtype=torch.float32, device=device).view(-1, 1)
    nll = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        before = float(nll(logits, targets).item())
    best_t, best_nll = 1.0, before
    for init_t in [0.7, 1.0, 1.3, 1.8, 2.5]:
        log_t = nn.Parameter(torch.tensor([math.log(init_t)], device=device))
        opt = optim.LBFGS([log_t], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(set_to_none=True)
            t = torch.exp(log_t).clamp(1e-3, 10.0)
            loss = nll(logits / t, targets)
            loss.backward()
            return loss
        try:
            opt.step(closure)
            with torch.no_grad():
                t = float(torch.exp(log_t).clamp(1e-3, 10.0).item())
                n = float(nll(logits / t, targets).item())
            if n < best_nll:
                best_nll, best_t = n, t
        except RuntimeError:
            continue
    return best_t, before, best_nll


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits_list, labels_list = [], []
    for x0, x1, xa, y in loader:
        x0 = x0.to(device, non_blocking=True)
        x1 = x1.to(device, non_blocking=True)
        xa = xa.to(device, non_blocking=True)
        z = model(x0, x1, xa).view(-1).float().cpu().numpy()
        logits_list.append(z)
        labels_list.append(y.numpy())
    return np.concatenate(logits_list), np.concatenate(labels_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_manifest_csv", type=str, default=MANIFEST_DEFAULT)
    parser.add_argument("--note", type=str, default="PairedBase_E2E_Swin_CrossAttnConcat")
    parser.add_argument("--learning_rate", type=float, default=1.0e-3)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.1)
    parser.add_argument("--llrd_decay", type=float, default=0.85)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--drop_rate", type=float, default=0.2)
    parser.add_argument("--drop_path_rate", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--bce_lambda", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp_bf16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts = datetime.now().strftime("%m%d_%H%M%S")
    run_tag = f"{args.note}_{ts}_LR{args.learning_rate:g}_WU{args.warmup_epochs}_S{args.seed}"

    ckpt_run = os.path.join(CKPT_ROOT, run_tag)
    train_run = os.path.join(TRAIN_OUT_ROOT, run_tag)
    oof_run = os.path.join(OOF_OUT_ROOT, run_tag)
    os.makedirs(ckpt_run, exist_ok=True)
    os.makedirs(train_run, exist_ok=True)
    os.makedirs(oof_run, exist_ok=True)
    os.makedirs(COMPARE_OUT_ROOT, exist_ok=True)

    df = pd.read_csv(args.master_manifest_csv)
    tv_df = df[df["split_set"] == "train_valid"].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "test"].copy().reset_index(drop=True)

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.98, 1.02)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(5.0),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_loader = DataLoader(PairedThreeModDataset(test_df, tf_val), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    focal = FocalBCELoss(0.5, 0.5, 2.0)
    bce_fn = nn.BCEWithLogitsLoss()
    use_bf16 = bool(args.amp_bf16) and (device.type == "cuda")

    print(f"=== E2E 3-Branch Swin CrossAttn+Concat Fusion | RunTag={run_tag} | Device={device} | BF16={use_bf16} ===", flush=True)
    t_all = time.time()
    oof_dfs = []
    fold_summaries = []
    test_fold_cal_logits = []

    for fold in range(1, NUM_FOLDS + 1):
        f_t0 = time.time()
        tr_df = tv_df[tv_df["fold_id"] != fold].reset_index(drop=True)
        va_df = tv_df[tv_df["fold_id"] == fold].reset_index(drop=True)
        assert len(set(tr_df["patient_id"]).intersection(set(va_df["patient_id"]))) == 0

        tr_loader = DataLoader(PairedThreeModDataset(tr_df, tf_train), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        va_loader = DataLoader(PairedThreeModDataset(va_df, tf_val), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

        set_seed(args.seed + fold)
        model = SwinThreeBranchCrossAttnFusion(pretrained=True, drop_rate=args.drop_rate, drop_path_rate=args.drop_path_rate).to(device)
        optimizer = build_llrd_optimizer(model, args.learning_rate, args.weight_decay, args.backbone_lr_mult, args.llrd_decay)
        scheduler = build_warmup_cosine(optimizer, args.num_epochs, args.warmup_epochs)

        best_score = -1e9
        best_state = None
        best_ep = -1
        best_val_auc = 0.0
        best_val_bce = 1e9
        pat = 0

        for ep in range(1, args.num_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for x0, x1, xa, y in tr_loader:
                x0 = x0.to(device, non_blocking=True)
                x1 = x1.to(device, non_blocking=True)
                xa = xa.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z = model(x0, x1, xa)
                    loss = focal(z.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            z_va, y_va = predict_loader(model, va_loader, device)
            p_va = sigmoid(z_va)
            va_bce = float(bce_fn(torch.tensor(z_va).view(-1, 1), torch.tensor(y_va, dtype=torch.float32).view(-1, 1)).item())
            va_auc = float(roc_auc_score(y_va, p_va))
            comp = va_auc - args.bce_lambda * va_bce

            if comp > best_score + 1e-4:
                best_score = comp
                best_ep = ep
                best_val_auc = va_auc
                best_val_bce = va_bce
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= args.patience:
                    break

        model.load_state_dict(best_state, strict=True)
        z_va, y_va = predict_loader(model, va_loader, device)
        t_star, nll_b, nll_a = calibrate_temperature(z_va, y_va, device)
        z_va_cal = z_va / t_star
        p_va_cal = sigmoid(z_va_cal)

        # Save fold checkpoint
        f_ckpt_dir = os.path.join(ckpt_run, "Kfold", f"fold{fold}")
        os.makedirs(f_ckpt_dir, exist_ok=True)
        torch.save({
            "model_state_dict": best_state,
            "temperature": float(t_star),
            "fold": fold,
            "best_epoch": best_ep,
            "val_auc": best_val_auc,
            "val_bce_uncal": nll_b,
            "val_bce_cal": nll_a,
        }, os.path.join(f_ckpt_dir, "model_best.pth"))

        # Test inference with best checkpoint
        z_te, _ = predict_loader(model, test_loader, device)
        test_fold_cal_logits.append(z_te / t_star)

        sub_oof = va_df[["exam_key", "patient_id", "y_true", "fold_id"]].copy()
        sub_oof["logit_uncal"] = z_va
        sub_oof["temperature"] = t_star
        sub_oof["logit_calib"] = z_va_cal
        sub_oof["prob_calib"] = p_va_cal
        oof_dfs.append(sub_oof)

        fold_summaries.append({
            "fold": fold, "best_epoch": best_ep, "val_auc": best_val_auc,
            "val_bce_uncal": nll_b, "val_bce_cal": nll_a, "temperature": t_star,
            "time_sec": round(time.time() - f_t0, 1),
        })
        print(f"  [E2E Fold {fold}/5] best_ep={best_ep:2d} | val_auc={best_val_auc:.4f} | "
              f"val_bce: {nll_b:.4f}->{nll_a:.4f} (T*={t_star:.3f}) | {time.time()-f_t0:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    oof_all = pd.concat(oof_dfs, ignore_index=True)
    oof_csv = os.path.join(oof_run, "all_folds_oof.csv")
    oof_all.to_csv(oof_csv, index=False)

    oof_auc = float(roc_auc_score(oof_all["y_true"], oof_all["prob_calib"]))
    oof_pr = float(average_precision_score(oof_all["y_true"], oof_all["prob_calib"]))
    oof_bce = float(bce_fn(torch.tensor(oof_all["logit_calib"].to_numpy(), dtype=torch.float32).view(-1, 1),
                           torch.tensor(oof_all["y_true"].to_numpy(), dtype=torch.float32).view(-1, 1)).item())

    # 5-fold calibrated-logit ensemble on test
    te_logit_ens = np.mean(np.stack(test_fold_cal_logits, axis=0), axis=0)
    te_prob_ens = sigmoid(te_logit_ens)
    te_out = test_df[["exam_key", "patient_id", "y_true"]].copy()
    te_out["logit_calib"] = te_logit_ens
    te_out["prob_calib"] = te_prob_ens
    te_out.to_csv(os.path.join(oof_run, "heldout_test_preds.csv"), index=False)

    summary = {
        "run_tag": run_tag,
        "architecture": "E2E_Swin_CrossAttnConcat",
        "oof_auroc": oof_auc, "oof_auprc": oof_pr, "oof_bce": oof_bce,
        "test_auroc": float(roc_auc_score(te_out["y_true"], te_prob_ens)),
        "test_auprc": float(average_precision_score(te_out["y_true"], te_prob_ens)),
        "folds": fold_summaries,
        "total_min": round((time.time() - t_all) / 60.0, 2),
    }
    with open(os.path.join(train_run, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== E2E DONE in {summary['total_min']} min | OOF AUROC={oof_auc:.4f} PR={oof_pr:.4f} BCE={oof_bce:.4f} | "
          f"Test AUROC={summary['test_auroc']:.4f} PR={summary['test_auprc']:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
