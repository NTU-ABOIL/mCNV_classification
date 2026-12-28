# Swin_train_singlemode_oof.py

"""
Swin_Tiny base model training (OOF val output) for mCNV binary classification.

Outputs
-------
checkpoints/
    <model_name>/<modality>/<RunTag>/Kfold/foldx/
        model_best.pth
        checkpoint_last.pth
    <model_name>/<modality>/<RunTag>/Best_foldx/

outputs/training/
    <model_name>/<modality>/<RunTag>/Kfold/foldx/
        training.log
        metrics.csv
        learning_curves.png
        fold_summary.json
    <model_name>/<modality>/<RunTag>/Best_foldx/
    <model_name>/<modality>/<RunTag>/RUN_CONFIG.txt
    <model_name>/<modality>/<RunTag>/run_config.json
    <model_name>/<modality>/<RunTag>/summary.json

outputs/oof_predictions/
    <model_name>/<modality>/<RunTag>/all_folds_oof.csv

Terminal
-------
python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT0
python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCT1
python Swin_train_singlemode_oof.py --model_name swin_tiny --modality OCTA3
"""

import os
import gc
import re
import csv
import json
import math
import time
import random
import shutil
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)

from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from Swin_model_factory import (
    create_model,
    normalize_model_name,
    get_backbone_name,
)


# deterministic
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ===================== DEFAULT CONFIG =====================
PROJECT_ROOT_DIR = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MASTER_MANIFEST_CSV = os.path.join(
    PROJECT_ROOT_DIR,
    "outputs", "manifests", "master_split", "master_manifest.csv"
)

CHECKPOINT_ROOT      = os.path.join(PROJECT_ROOT_DIR, "checkpoints")
TRAINING_OUTPUT_ROOT = os.path.join(PROJECT_ROOT_DIR, "outputs", "training")
OOF_ROOT             = os.path.join(PROJECT_ROOT_DIR, "outputs", "oof_predictions")

CLASS_NAMES = ["inactive", "active"]
NUM_CLASSES = 1
IMG_SIZE = 224
NUM_WORKERS = 4
RANDOM_SEED = 42
NUM_FOLDS = 5

# execution control
EXECUTE_SINGLE_FOLD = False
SINGLE_FOLD_INDEX = 1  # 1-based fold index if EXECUTE_SINGLE_FOLD=True

# train
BATCH_SIZE = 16
NUM_EPOCHS = 100
LR = 2e-6
WEIGHT_DECAY = 0.05  # original 0.01 or 0.05 (seems bad)
GRAD_CLIP = 1.0
DROP_RATE = 0.2  # original 0.0

# optimizer / unfreeze
UNFREEZE_MODE = "LLRD_FULL"   # FIXED_BACKBONE / FULL_FINETUNE / LLRD_FULL
BACKBONE_LR_MULT = 0.1
LLRD_DECAY = 0.85

# focal-bce
FOCAL_LOSS_ALPHA = {
    "OCT0": [0.5, 0.5],
    "OCT1": [0.5, 0.5],
    "OCTA3": [0.5, 0.5],
}
"""
org:
FOCAL_LOSS_ALPHA = {
    "OCT0": [0.110, 0.890],
    "OCT1": [0.113, 0.887],
    "OCTA3": [0.130, 0.870],
}
FOCAL_LOSS_ALPHA = {
    "OCT0": [0.4, 3.2],
    "OCT1": [0.4, 3.2],
    "OCTA3": [0.3, 3.2],
}
"""
FOCAL_LOSS_GAMMA = 2.0

# weighted sampler
USE_WEIGHTED_SAMPLER = True
MANUAL_SAMPLE_WEIGHTS = {
    "OCT0": [1.0, 2.9],
    "OCT1": [1.0, 2.8],
    "OCTA3": [1.0, 2.6],
}
"""
org:
    "OCT0": [1.0, 3.0],
    "OCT1": [1.0, 3.0],
    "OCTA3": [1.0, 2.5],
"""

# TS / early stop
USE_TEMPERATURE_SCALING = True
EARLY_STOPPING_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-4

# composite score
COMPOSITE_BCE_LAMBDA = 0.25  # 0.15–0.25 ranking (ROC-AUC) for downstream stacking; 0.35–0.50 for stronger val_bce penalty


# ===================== UTILS =====================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fmt(x: float) -> str:
    return f"{x:.6g}"


def open_log(folder: str):
    ensure_dir(folder)
    return open(os.path.join(folder, "training.log"), "a", buffering=1, encoding="utf-8")


def log(logf, msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    if logf is not None:
        logf.write(line + "\n")
        logf.flush()


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_run_config_txt(txt_path: str, params: dict):
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("RUN CONFIG\n")
        f.write("=" * 80 + "\n")
        for k, v in params.items():
            if isinstance(v, (list, tuple, dict)):
                f.write(f"{k}={json.dumps(v, ensure_ascii=False)}\n")
            else:
                f.write(f"{k}={v}\n")


def init_metrics_csv(csv_path: str):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "lr_max", "lr_min",
            "train_focal_loss", "train_bce", "train_acc",
            "val_bce", "val_acc", "val_auc", "val_pr_auc",
            "val_prec_05", "val_rec_05", "val_f1_05",
            "val_thr_f1", "val_prec_opt", "val_rec_opt", "val_f1_opt",
            "val_thr_youden",
            "val_composite",
        ])


def append_metrics_csv(
    csv_path: str,
    epoch: int,
    lr_max: float,
    lr_min: float,
    train_focal_loss: float,
    train_bce: float,
    train_acc: float,
    val_bce: float,
    val_acc: float,
    val_composite: float,
    m: dict,
):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            int(epoch), float(lr_max), float(lr_min),
            float(train_focal_loss), float(train_bce), float(train_acc),
            float(val_bce), float(val_acc),
            m["val_auc"], m["val_pr_auc"],
            m["val_prec_05"], m["val_rec_05"], m["val_f1_05"],
            m["val_thr_f1"], m["val_prec_opt"], m["val_rec_opt"], m["val_f1_opt"],
            m["val_thr_youden"],
            float(val_composite),
        ])


def safe_auc(labels, probs) -> float:
    try:
        v = roc_auc_score(labels, probs)
        if not np.isfinite(v):
            return 0.0
        return float(v)
    except Exception:
        return 0.0


def normalize_manifest_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in ["exam_key", "patient_id", "eye", "exam_date", "split_set"]:
        if col in out.columns:
            out[col] = out[col].astype(str)

    if "y_true" in out.columns:
        out["y_true"] = pd.to_numeric(out["y_true"], errors="coerce")

    for col in [
        "has_oct0", "has_oct1", "has_octa3",
        "has_oct_pair", "is_complete_three_path",
        "label_conflict", "fold_id"
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


# ===================== DATASET =====================
class ManifestImageDataset(Dataset):
    """
    One row = one exam unit from master_manifest.csv.
    Image path is selected by modality.
    """

    def __init__(self, df: pd.DataFrame, modality: str, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.modality = modality
        self.transform = transform

        path_col_map = {
            "OCT0": "oct0_image_path",
            "OCT1": "oct1_image_path",
            "OCTA3": "octa3_image_path",
        }
        self.path_col = path_col_map[modality]

        self.image_paths = self.df[self.path_col].astype(str).tolist()
        self.targets = self.df["y_true"].astype(int).to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        y = int(self.targets[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, y


# ===================== LOSSES =====================
class FocalBCELoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        if alpha is None:
            self.alpha_neg, self.alpha_pos = 1.0, 1.0
        else:
            self.alpha_neg = float(alpha[0])
            self.alpha_pos = float(alpha[1])
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError(f"label_smoothing must be in [0, 0.5); got {self.label_smoothing}")

    def forward(self, logits, targets):
        if logits.ndim != 2 or logits.size(1) != 1:
            raise ValueError("FocalBCELoss expects logits shape [B,1].")

        t_hard = targets.view(-1, 1).float()
        bce_hard = F.binary_cross_entropy_with_logits(logits, t_hard, reduction="none")

        if self.label_smoothing > 0.0:
            t_smooth = t_hard * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            bce_loss = F.binary_cross_entropy_with_logits(logits, t_smooth, reduction="none")
        else:
            bce_loss = bce_hard

        alpha_t = t_hard * self.alpha_pos + (1.0 - t_hard) * self.alpha_neg
        if self.gamma > 0.0:
            pt = torch.exp(-bce_hard)
            focal_factor = (1.0 - pt).clamp_min(1e-7).pow(self.gamma)
        else:
            focal_factor = 1.0

        return (alpha_t * focal_factor * bce_loss).mean()


# ===================== MODEL / OPTIMIZER =====================
def set_requires_grad(model: nn.Module, requires_grad: bool):
    for p in model.parameters():
        p.requires_grad = requires_grad


def apply_unfreeze_mode(model: nn.Module, mode: str):
    mode = str(mode).upper()

    if mode == "FIXED_BACKBONE":
        set_requires_grad(model, False)

        found = False
        for head_name in ["head", "classifier", "fc"]:
            if hasattr(model, head_name):
                head_module = getattr(model, head_name)
                if isinstance(head_module, nn.Module):
                    for p in head_module.parameters():
                        p.requires_grad = True
                    found = True

        if not found:
            for name, p in model.named_parameters():
                if any(k in name.lower() for k in ["head", "classifier", "fc"]):
                    p.requires_grad = True

    elif mode in ("FULL_FINETUNE", "LLRD_FULL"):
        set_requires_grad(model, True)

    else:
        raise ValueError(f"Unknown UNFREEZE_MODE={mode}")


def is_no_weight_decay(name: str, param: torch.Tensor, swin_no_wd_pos: bool = False) -> bool:
    if name.endswith(".bias") or param.ndim == 1:
        return True
    lname = name.lower()
    if "norm" in lname or "bn" in lname:
        return True
    if swin_no_wd_pos and (
        "relative_position_bias_table" in lname or "absolute_pos_embed" in lname
    ):
        return True
    return False


def swin_layer_id_from_name(name: str) -> int:
    if name.startswith("patch_embed"):
        return 0
    if name.startswith("layers.0"):
        return 1
    if name.startswith("layers.1"):
        return 2
    if name.startswith("layers.2"):
        return 3
    if name.startswith("layers.3"):
        return 4
    if name.startswith("norm"):
        return 5
    return 0


def backbone_layer_id_from_name(model_name: str, name: str):
    """
    Return (is_head, layer_id, max_backbone_id) for fair LLRD across all supported backbones.
    """
    if model_name == "swin_tiny":
        return name.startswith("head"), swin_layer_id_from_name(name), 5

    if model_name == "convnext_tiny":
        if name.startswith("head.fc"):
            return True, 0, 5
        if name.startswith("stem"):
            return False, 0, 5
        if name.startswith("stages."):
            return False, int(name.split(".")[1]) + 1, 5
        if name.startswith("head.norm"):
            return False, 5, 5
        return False, 0, 5

    if model_name == "retfound":
        if name.startswith("head."):
            return True, 0, 25
        if name.startswith("patch_embed") or name in ("cls_token", "pos_embed"):
            return False, 0, 25
        if name.startswith("blocks."):
            return False, int(name.split(".")[1]) + 1, 25
        if name.startswith("norm."):
            return False, 25, 25
        return False, 0, 25

    if model_name == "efficientnet_b0":
        if name.startswith("classifier"):
            return True, 0, 8
        if name.startswith("conv_stem") or name.startswith("bn1"):
            return False, 0, 8
        if name.startswith("blocks."):
            return False, int(name.split(".")[1]) + 1, 8
        if name.startswith("conv_head") or name.startswith("bn2"):
            return False, 8, 8
        return False, 0, 8

    if model_name == "vgg16":
        if name.startswith("head."):
            return True, 0, 5
        if name.startswith("pre_logits."):
            return False, 5, 5
        if name.startswith("features."):
            idx = int(name.split(".")[1])
            if idx <= 4:
                return False, 0, 5
            if idx <= 9:
                return False, 1, 5
            if idx <= 16:
                return False, 2, 5
            if idx <= 23:
                return False, 3, 5
            return False, 4, 5
        return False, 0, 5

    return False, 0, 1


def build_optimizer(
    model: nn.Module,
    model_name: str,
    lr: float,
    weight_decay: float,
    unfreeze_mode: str,
    backbone_lr_mult: float,
    llrd_decay: float,
    swin_no_wd_pos: bool = False,
):
    mode = str(unfreeze_mode).upper()

    if mode == "FULL_FINETUNE":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if mode == "FIXED_BACKBONE":
        params = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if mode == "LLRD_FULL":
        groups = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue

            is_head, lid, max_backbone_id = backbone_layer_id_from_name(model_name, name)
            if is_head:
                pg_lr = lr
            else:
                pg_lr = lr * backbone_lr_mult * (llrd_decay ** (max_backbone_id - lid))
                if 0 > lid or lid > max_backbone_id:
                    raise ValueError(f"Unexpected layer_id={lid} for {name}")

            pg_wd = 0.0 if is_no_weight_decay(name, p, swin_no_wd_pos=swin_no_wd_pos) else weight_decay
            key = (pg_lr, pg_wd)

            if key not in groups:
                groups[key] = {"params": [], "lr": pg_lr, "weight_decay": pg_wd}
            groups[key]["params"].append(p)

        return optim.AdamW(list(groups.values()))

    raise ValueError(f"Unknown UNFREEZE_MODE={mode}")


def build_warmup_cosine_scheduler(
    optimizer: optim.Optimizer,
    num_epochs: int,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.01,
    start_factor: float = 0.1,
):
    warmup_ep = int(max(0, min(warmup_epochs, max(0, num_epochs - 1))))

    def lr_lambda(epoch: int) -> float:
        if warmup_ep > 0 and epoch < warmup_ep:
            return start_factor + (1.0 - start_factor) * (epoch / float(warmup_ep))
        progress = (epoch - warmup_ep) / float(max(1, num_epochs - warmup_ep))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def log_optimizer_param_groups(model: nn.Module, optimizer: optim.Optimizer, logf):
    id_to_name = {id(p): name for name, p in model.named_parameters()}
    log(logf, "-" * 60)
    log(logf, "[Optimizer Param Groups — Initial LR Check]")
    for i, pg in enumerate(optimizer.param_groups):
        names = [id_to_name.get(id(p), "unknown") for p in pg["params"]]
        prefixes = sorted({
            ".".join(n.split(".")[:2]) if n.startswith("layers.") else n.split(".")[0]
            for n in names
        })
        n_params = sum(p.numel() for p in pg["params"])
        log(
            logf,
            f"  Group {i:2d} | lr={pg['lr']:.3e} | wd={pg['weight_decay']:<5g} | "
            f"tensors={len(pg['params']):3d} | params={n_params:9,d} | layers={prefixes}"
        )
    log(logf, "-" * 60)


# ===================== TEMPERATURE SCALING =====================
def calibrate_temperature(val_loader, model, device):
    model.eval()
    nll = nn.BCEWithLogitsLoss()
    logits_all, targets_all = [], []

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="Collect val logits for TS"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            z = model(x)
            logits_all.append(z)
            targets_all.append(y.view(-1, 1).float())

    if len(logits_all) == 0:
        return 1.0, None, None

    logits = torch.cat(logits_all, dim=0)
    targets = torch.cat(targets_all, dim=0)

    with torch.no_grad():
        before = float(nll(logits, targets).item())

    best_t = 1.0
    best_nll = before

    for init_t in [0.7, 1.0, 1.3, 1.8, 2.5]:
        log_t = nn.Parameter(torch.tensor([np.log(init_t)], device=device))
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
                best_nll = n
                best_t = t
        except RuntimeError:
            continue

    if best_nll >= before:
        return 1.0, before, before

    return best_t, before, best_nll


# ===================== PLOTS =====================
def plot_learning_curves(history: dict, save_path: str):
    """
    Left  : train/valid accuracy
    Right : train BCE / valid BCE
    """
    if len(history["train_focal_loss"]) == 0:
        return

    epochs = range(1, len(history["train_focal_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_acc"], "b-", label="Training", linewidth=2)
    ax1.plot(epochs, history["val_acc"], "r-", label="Validation", linewidth=2)
    ax1.set_title("Training and Validation Accuracy", fontsize=16, fontweight="bold")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["train_bce"], "b-", label="Training", linewidth=2)
    ax2.plot(epochs, history["val_bce"], "r-", label="Validation", linewidth=2)
    ax2.set_title("Training and Validation Loss", fontsize=16, fontweight="bold")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("BCE Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ===================== DATA PREP =====================
def load_master_manifest(master_csv: str, modality: str) -> pd.DataFrame:
    if not os.path.isfile(master_csv):
        raise FileNotFoundError(master_csv)

    df = pd.read_csv(master_csv)
    df = normalize_manifest_dtypes(df)

    required_cols = [
        "exam_key", "patient_id", "split_set", "y_true", "fold_id",
        "has_oct0", "has_oct1", "has_octa3",
        "oct0_image_path", "oct1_image_path", "octa3_image_path"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in master_manifest.csv: {missing}")

    df = df[df["label_conflict"] == 0].copy()
    df = df[df["y_true"].notna()].copy()

    if modality == "OCT0":
        df = df[df["has_oct0"] == 1].copy()
        df = df[df["oct0_image_path"].notna()].copy()
    elif modality == "OCT1":
        df = df[df["has_oct1"] == 1].copy()
        df = df[df["oct1_image_path"].notna()].copy()
    elif modality == "OCTA3":
        df = df[df["has_octa3"] == 1].copy()
        df = df[df["octa3_image_path"].notna()].copy()
    else:
        raise ValueError(f"Unsupported modality={modality}")

    train_valid_df = df[df["split_set"] == "train_valid"].copy()
    valid_folds = sorted(train_valid_df["fold_id"].dropna().astype(int).unique().tolist())
    if set(valid_folds) != set(range(1, NUM_FOLDS + 1)):
        raise ValueError(
            f"Unexpected fold_id set for train_valid {modality}: {valid_folds}. "
            f"Expected {list(range(1, NUM_FOLDS + 1))}"
        )

    return df.reset_index(drop=True)


def build_fold_dfs(df: pd.DataFrame, fold_id: int):
    train_df = df[(df["split_set"] == "train_valid") & (df["fold_id"] != fold_id)].copy().reset_index(drop=True)
    val_df = df[(df["split_set"] == "train_valid") & (df["fold_id"] == fold_id)].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "test"].copy().reset_index(drop=True)

    train_patients = set(train_df["patient_id"].astype(str).tolist())
    val_patients = set(val_df["patient_id"].astype(str).tolist())
    if len(train_patients.intersection(val_patients)) != 0:
        raise RuntimeError(f"Patient leakage detected in fold {fold_id}")

    return train_df, val_df, test_df


def compute_composite_score(val_auc: float, val_bce: float, bce_lambda: float = COMPOSITE_BCE_LAMBDA) -> float:
    if not np.isfinite(val_auc) or not np.isfinite(val_bce):
        return float("-inf")
    return float(val_auc) - float(bce_lambda) * float(val_bce)


def compute_val_metrics(labels, probs) -> dict:
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)

    # 1. Threshold-free ranking metrics
    val_auc = safe_auc(y_true, y_prob)

    try:
        val_pr_auc = float(average_precision_score(y_true, y_prob))
        if not np.isfinite(val_pr_auc):
            val_pr_auc = 0.0
    except Exception:
        val_pr_auc = 0.0

    # 2. Fixed 0.5 threshold metrics
    y_pred_05 = (y_prob >= 0.5).astype(np.int64)
    prec_05, rec_05, f1_05, _ = precision_recall_fscore_support(
        y_true, y_pred_05, average="binary", zero_division=0
    )

    # 3. F1-optimal threshold metrics (from PR curve)
    prec_curve, rec_curve, pr_thrs = precision_recall_curve(y_true, y_prob)
    if len(pr_thrs) > 0:
        f1_curve = (2.0 * prec_curve[:-1] * rec_curve[:-1]) / (
            prec_curve[:-1] + rec_curve[:-1] + 1e-12
        )
        best_idx = int(np.argmax(f1_curve))
        thr_f1 = float(pr_thrs[best_idx])
        prec_f1 = float(prec_curve[best_idx])
        rec_f1 = float(rec_curve[best_idx])
        f1_opt = float(f1_curve[best_idx])
    else:
        thr_f1, prec_f1, rec_f1, f1_opt = 0.5, float(prec_05), float(rec_05), float(f1_05)

    # 4. Youden's J optimal threshold (max(TPR - FPR))
    try:
        fpr, tpr, roc_thrs = roc_curve(y_true, y_prob)
        j_idx = int(np.argmax(tpr - fpr))
        thr_youden = float(roc_thrs[j_idx])
    except Exception:
        thr_youden = 0.5

    return {
        "val_auc": float(val_auc),
        "val_pr_auc": float(val_pr_auc),
        "val_prec_05": float(prec_05),
        "val_rec_05": float(rec_05),
        "val_f1_05": float(f1_05),
        "val_thr_f1": float(thr_f1),
        "val_prec_opt": float(prec_f1),
        "val_rec_opt": float(rec_f1),
        "val_f1_opt": float(f1_opt),
        "val_thr_youden": float(thr_youden),
    }


def resolve_loss_sampler_cfg(modality: str, args):
    if args.no_ws and args.ws_pos is not None:
        raise ValueError("Cannot pass both --no_ws and --ws_pos.")
    if not USE_WEIGHTED_SAMPLER and args.ws_pos is not None:
        raise ValueError("USE_WEIGHTED_SAMPLER is False; cannot apply --ws_pos.")

    focal_gamma = float(FOCAL_LOSS_GAMMA if args.gamma is None else args.gamma)
    if focal_gamma < 0.0:
        raise ValueError(f"--gamma must be >= 0; got {focal_gamma}")

    if args.alpha_pos is None:
        focal_alpha = [float(x) for x in FOCAL_LOSS_ALPHA[modality]]
    elif args.alpha_pos == 1.0:
        focal_alpha = [1.0, 1.0]
    elif 0.0 < args.alpha_pos < 1.0:
        focal_alpha = [round(1.0 - args.alpha_pos, 6), float(args.alpha_pos)]
    else:
        raise ValueError(f"--alpha_pos must be in (0, 1]; got {args.alpha_pos}")

    use_ws = USE_WEIGHTED_SAMPLER and (not args.no_ws)
    if args.ws_pos is None:
        sample_weights = [float(x) for x in MANUAL_SAMPLE_WEIGHTS[modality]]
    else:
        if args.ws_pos <= 0.0:
            raise ValueError(f"--ws_pos must be > 0; got {args.ws_pos}")
        sample_weights = [float(MANUAL_SAMPLE_WEIGHTS[modality][0]), float(args.ws_pos)]

    return focal_alpha, focal_gamma, use_ws, sample_weights


def validate_args(args):
    if args.learning_rate <= 0.0:
        raise ValueError(f"--learning_rate must be > 0; got {args.learning_rate}")
    if args.warmup_epochs < 0:
        raise ValueError(f"--warmup_epochs must be >= 0; got {args.warmup_epochs}")
    if args.grad_accum < 1:
        raise ValueError(f"--grad_accum must be >= 1; got {args.grad_accum}")
    if not (0.0 <= args.label_smoothing < 0.5):
        raise ValueError(f"--label_smoothing must be in [0, 0.5); got {args.label_smoothing}")
    if args.weight_decay < 0.0:
        raise ValueError(f"--weight_decay must be >= 0; got {args.weight_decay}")
    if not (0.0 <= args.drop_rate < 1.0):
        raise ValueError(f"--drop_rate must be in [0, 1); got {args.drop_rate}")
    if not (0.0 <= args.drop_path_rate < 1.0):
        raise ValueError(f"--drop_path_rate must be in [0, 1); got {args.drop_path_rate}")
    if args.llrd_decay <= 0.0:
        raise ValueError(f"--llrd_decay must be > 0; got {args.llrd_decay}")
    if args.backbone_lr_mult <= 0.0:
        raise ValueError(f"--backbone_lr_mult must be > 0; got {args.backbone_lr_mult}")
    if args.bce_lambda < 0.0:
        raise ValueError(f"--bce_lambda must be >= 0; got {args.bce_lambda}")
    if args.patience < 1:
        raise ValueError(f"--patience must be >= 1; got {args.patience}")
    if not (0.0 < args.crop_scale_min <= 1.0):
        raise ValueError(f"--crop_scale_min must be in (0, 1]; got {args.crop_scale_min}")
    if args.rotation_deg < 0.0:
        raise ValueError(f"--rotation_deg must be >= 0; got {args.rotation_deg}")


# ===================== TRAIN ONE FOLD =====================
def train_one_fold(
    fold_num: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device,
    model_name: str,
    modality: str,
    ckpt_run_dir: str,
    train_run_dir: str,
    per_fold_oof_dir: str,
    args,
):
    ckpt_fold_dir = os.path.join(ckpt_run_dir, "Kfold", f"fold{fold_num}")
    train_fold_dir = os.path.join(train_run_dir, "Kfold", f"fold{fold_num}")
    ensure_dir(ckpt_fold_dir)
    ensure_dir(train_fold_dir)
    ensure_dir(per_fold_oof_dir)

    logf = open_log(train_fold_dir)
    metrics_csv_path = os.path.join(train_fold_dir, "metrics.csv")
    learning_curves_png_path = os.path.join(train_fold_dir, "learning_curves.png")

    model_best_path = os.path.join(ckpt_fold_dir, "model_best.pth")
    checkpoint_last_path = os.path.join(ckpt_fold_dir, "checkpoint_last.pth")

    init_metrics_csv(metrics_csv_path)
    focal_alpha, focal_gamma, use_ws, sample_weights = resolve_loss_sampler_cfg(modality, args)

    tf_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tf_ops = [
        transforms.RandomResizedCrop(
            IMG_SIZE,
            scale=(args.crop_scale_min, 1.0),
            ratio=(0.98, 1.02),
        ),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(args.rotation_deg),
    ]
    if not args.no_blur:
        tf_ops.append(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)))
    tf_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_train = transforms.Compose(tf_ops)

    train_set = ManifestImageDataset(train_df, modality=modality, transform=tf_train)
    val_set = ManifestImageDataset(val_df, modality=modality, transform=tf_val)

    with open(os.path.join(train_fold_dir, "fold_config.txt"), "w", encoding="utf-8") as fcfg:
        fcfg.write("=" * 80 + "\n")
        fcfg.write(f"FOLD {fold_num} CONFIG\n")
        fcfg.write("=" * 80 + "\n")
        fcfg.write(f"Train exam units: {len(train_df)}\n")
        fcfg.write(f"  Train[inactive] = {(train_df['y_true'] == 0).sum()}\n")
        fcfg.write(f"  Train[active]   = {(train_df['y_true'] == 1).sum()}\n")
        fcfg.write(f"Train patients: {train_df['patient_id'].nunique()}\n")
        fcfg.write(f"Val exam units: {len(val_df)}\n")
        fcfg.write(f"  Val[inactive] = {(val_df['y_true'] == 0).sum()}\n")
        fcfg.write(f"  Val[active]   = {(val_df['y_true'] == 1).sum()}\n")
        fcfg.write(f"Val patients: {val_df['patient_id'].nunique()}\n")

    with open(os.path.join(train_fold_dir, "train_exam_keys.txt"), "w", encoding="utf-8") as f:
        for k in train_df["exam_key"].astype(str).tolist():
            f.write(k + "\n")

    with open(os.path.join(train_fold_dir, "val_exam_keys.txt"), "w", encoding="utf-8") as f:
        for k in val_df["exam_key"].astype(str).tolist():
            f.write(k + "\n")

    if use_ws:
        train_targets = train_df["y_true"].astype(int).to_numpy()
        cls_w = torch.as_tensor(sample_weights, dtype=torch.double)
        tr_targets_t = torch.tensor(train_targets, dtype=torch.long)
        sample_w = cls_w[tr_targets_t].double().cpu()

        sampler = WeightedRandomSampler(
            sample_w,
            num_samples=len(sample_w),
            replacement=True
        )

        train_loader = DataLoader(
            train_set,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=NUM_WORKERS > 0
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=NUM_WORKERS > 0
        )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0
    )

    model = create_model(
        model_name=model_name,
        num_classes=1,
        pretrained=not args.no_pretrained,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
    ).to(device)

    apply_unfreeze_mode(model, UNFREEZE_MODE)

    focal = FocalBCELoss(
        alpha=focal_alpha,
        gamma=focal_gamma,
        label_smoothing=args.label_smoothing,
    )
    bce = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model=model,
        model_name=model_name,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        unfreeze_mode=UNFREEZE_MODE,
        backbone_lr_mult=args.backbone_lr_mult,
        llrd_decay=args.llrd_decay,
        swin_no_wd_pos=args.swin_no_wd_pos,
    )
    if fold_num == 1:
        log_optimizer_param_groups(model, optimizer, logf)

    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        num_epochs=NUM_EPOCHS,
        warmup_epochs=args.warmup_epochs,
    )

    grad_accum = max(1, int(args.grad_accum))

    history = {
        "train_focal_loss": [],
        "train_bce": [],
        "train_acc": [],
        "val_bce": [],
        "val_acc": [],
        "val_auc": [],
    }

    best_val_oof_df = None
    best_score = float("-inf")
    best_val_bce = float("inf")
    best_val_auc = 0.0
    best_epoch = -1
    patience = 0

    log(
        logf,
        f"Start Fold {fold_num} | MODEL={model_name}({get_backbone_name(model_name)}) "
        f"| WS={sample_weights if use_ws else 'off'} "
        f"MODALITY={modality} BS={BATCH_SIZE} GA={grad_accum}(eff={BATCH_SIZE * grad_accum}) "
        f"EP={NUM_EPOCHS} WU={args.warmup_epochs} "
        f"LR={args.learning_rate} WD={args.weight_decay} NoPosWD={args.swin_no_wd_pos} "
        f"DR={args.drop_rate} DP={args.drop_path_rate} "
        f"UNFREEZE_MODE={UNFREEZE_MODE}(mul={args.backbone_lr_mult}, dec={args.llrd_decay}) "
        f"FocalAlpha={focal_alpha} FocalGamma={focal_gamma} LS={args.label_smoothing} "
        f"Blur={not args.no_blur} CropMin={args.crop_scale_min} Rot={args.rotation_deg} "
        f"Lam={args.bce_lambda} Pat={args.patience} Seed={args.seed}"
    )

    try:
        for ep in range(NUM_EPOCHS):
            # ---------- train ----------
            model.train()
            train_focal_sum = 0.0
            train_bce_sum = 0.0
            train_corr = 0
            train_tot = 0

            num_batches = max(1, len(train_loader))
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(
                enumerate(train_loader),
                total=num_batches,
                desc=f"Fold{fold_num} Epoch {ep+1}/{NUM_EPOCHS}"
            )

            for batch_idx, (x, y) in pbar:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                use_bf16 = bool(getattr(args, "amp_bf16", False)) and (device.type == "cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x)
                    raw_loss = focal(logits.float(), y)

                group_start = (batch_idx // grad_accum) * grad_accum
                group_size = min(grad_accum, num_batches - group_start)
                (raw_loss / float(group_size)).backward()

                is_step = ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) == num_batches)
                if is_step:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    bs = y.size(0)
                    train_focal_sum += float(raw_loss.item()) * bs

                    train_bce_batch = bce(logits.detach().float(), y.float().view(-1, 1))
                    train_bce_sum += float(train_bce_batch.item()) * bs

                    pred = (torch.sigmoid(logits.float()) >= 0.5).long().view(-1)
                    train_corr += (pred == y).sum().item()
                    train_tot += bs

                pbar.set_postfix({
                    "focal": f"{train_focal_sum / max(1, train_tot):.4f}",
                    "bce": f"{train_bce_sum / max(1, train_tot):.4f}",
                    "acc": f"{train_corr / max(1, train_tot):.4f}",
                })

            lrs = [pg["lr"] for pg in optimizer.param_groups]
            lr_max = max(lrs)
            lr_min = min(lrs)
            scheduler.step()
            train_focal_loss = train_focal_sum / max(1, train_tot)
            train_bce_loss = train_bce_sum / max(1, train_tot)
            train_acc = train_corr / max(1, train_tot)

            # ---------- validation ----------
            model.eval()
            val_bce_sum = 0.0
            val_corr = 0
            val_tot = 0

            probs, labels, logits_list = [], [], []

            with torch.no_grad():
                for x, y in tqdm(val_loader, desc=f"[Val] Fold{fold_num} Epoch{ep+1}/{NUM_EPOCHS}"):
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    z = model(x)
                    l = bce(z, y.float().view(-1, 1))

                    bs = y.size(0)
                    val_bce_sum += float(l.item()) * bs
                    val_tot += bs

                    pred = (torch.sigmoid(z) >= 0.5).long().view(-1)
                    val_corr += (pred == y).sum().item()

                    z_flat = z.view(-1)
                    p1 = torch.sigmoid(z_flat)

                    logits_list.extend(z_flat.detach().cpu().tolist())
                    probs.extend(p1.detach().cpu().tolist())
                    labels.extend(y.detach().cpu().tolist())

            val_bce = val_bce_sum / max(1, val_tot)
            val_acc = val_corr / max(1, val_tot)
            val_m = compute_val_metrics(labels, probs)
            val_auc = val_m["val_auc"]

            history["train_focal_loss"].append(train_focal_loss)
            history["train_bce"].append(train_bce_loss)
            history["train_acc"].append(train_acc)
            history["val_bce"].append(val_bce)
            history["val_acc"].append(val_acc)
            history["val_auc"].append(val_auc)

            comp_score = compute_composite_score(val_auc, val_bce, args.bce_lambda)

            append_metrics_csv(
                metrics_csv_path,
                epoch=ep + 1,
                lr_max=lr_max,
                lr_min=lr_min,
                train_focal_loss=train_focal_loss,
                train_bce=train_bce_loss,
                train_acc=train_acc,
                val_bce=val_bce,
                val_acc=val_acc,
                val_composite=comp_score,
                m=val_m,
            )

            log(
                logf,
                f"[Epoch {ep+1}] "
                f"lr_max={lr_max:.6g} lr_min={lr_min:.6g} "
                f"train_focal={train_focal_loss:.6f} "
                f"train_bce={train_bce_loss:.4f} val_bce={val_bce:.4f} "
                f"val_auc={val_m['val_auc']:.4f} val_pr_auc={val_m['val_pr_auc']:.4f} "
                f"F1@0.5={val_m['val_f1_05']:.4f} (P={val_m['val_prec_05']:.4f}, R={val_m['val_rec_05']:.4f}) "
                f"F1@opt={val_m['val_f1_opt']:.4f} (thr={val_m['val_thr_f1']:.3f})"
            )

            # always save latest
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "fold": fold_num,
                    "model_name": model_name,
                    "modality": modality,
                },
                checkpoint_last_path
            )

            improved = (comp_score - best_score) > EARLY_STOP_MIN_DELTA

            if improved:
                best_score = comp_score
                best_val_auc = val_auc
                best_val_bce = val_bce
                best_epoch = ep + 1
                patience = 0

                torch.save(
                    {
                        "epoch": ep,
                        "best_epoch": best_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_key_metric": float(best_score),
                        "val_nll": float(best_val_bce),
                        "val_acc": float(val_acc),
                        "val_auc": float(val_auc),
                        "fold": fold_num,
                        "model_name": model_name,
                        "modality": modality,
                    },
                    model_best_path
                )

                best_val_oof_df = val_df.copy().reset_index(drop=True)
                best_val_oof_df["logit_uncal"] = logits_list
                best_val_oof_df["prob_uncal"] = probs
                best_val_oof_df["fold"] = fold_num
                best_val_oof_df["best_epoch"] = best_epoch

                log(
                    logf,
                    f"[NEW_BEST] epoch={best_epoch} comp_score={comp_score:.6f} "
                    f"val_acc={val_acc:.4f} val_bce={val_bce:.6f} val_auc={val_auc:.4f}"
                )
            else:
                patience += 1
                if patience >= args.patience:
                    log(logf, f"[early stop] Fold {fold_num} at epoch {ep+1}")
                    break

        # save learning curves
        plot_learning_curves(history, learning_curves_png_path)
        log(logf, f"[saved learning curves] {learning_curves_png_path}")

        if not os.path.exists(model_best_path):
            raise RuntimeError(f"No best checkpoint saved for fold {fold_num}: {model_best_path}")

        cp = torch.load(model_best_path, map_location=device, weights_only=False)
        model.load_state_dict(cp["model_state_dict"])

        t_star, nll_before, nll_after = 1.0, None, None
        if USE_TEMPERATURE_SCALING:
            t_star, nll_before, nll_after = calibrate_temperature(val_loader, model, device)

        # overwrite best checkpoint with calibrated metadata
        torch.save(
            {
                "epoch": cp["epoch"],
                "best_epoch": cp.get("best_epoch", cp["epoch"]),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": cp.get("optimizer_state_dict"),
                "temperature": float(t_star),
                "val_key_metric": cp.get("val_key_metric"),
                "val_nll_uncal": float(cp["val_nll"]),
                "val_acc": float(cp["val_acc"]),
                "val_auc": float(cp["val_auc"]),
                "nll_beforeTS": None if nll_before is None else float(nll_before),
                "nll_afterTS": None if nll_after is None else float(nll_after),
                "fold": fold_num,
                "model_name": model_name,
                "modality": modality,
            },
            model_best_path
        )

        log(logf, f"[TS] T*={t_star:.6f} | NLL {nll_before}->{nll_after}")
        log(logf, f"[saved checkpoint] {model_best_path}")

        # save per-fold OOF csv under training/Kfold/foldx and temp merge folder
        if best_val_oof_df is not None:
            best_val_oof_df["temperature"] = float(t_star)
            best_val_oof_df["logit_calib"] = best_val_oof_df["logit_uncal"] / float(t_star)
            best_val_oof_df["prob_calib"] = 1.0 / (
                1.0 + np.exp(-np.clip(best_val_oof_df["logit_calib"], -60.0, 60.0))
            )
            best_val_oof_df["model_name"] = model_name
            best_val_oof_df["modality"] = modality

            keep_cols = [
                "exam_key", "patient_id", "split_set", "fold_id", "y_true",
                "has_oct0", "has_oct1", "has_octa3",
                "oct0_image_path", "oct1_image_path", "octa3_image_path",
                "model_name", "modality",
                "logit_uncal", "prob_uncal",
                "temperature", "logit_calib", "prob_calib",
                "fold", "best_epoch"
            ]

            fold_oof_csv_training = os.path.join(train_fold_dir, f"val_oof_predictions_fold{fold_num}.csv")
            best_val_oof_df[keep_cols].to_csv(fold_oof_csv_training, index=False, encoding="utf-8-sig")

            fold_oof_csv_merge = os.path.join(per_fold_oof_dir, f"fold{fold_num}_oof.csv")
            best_val_oof_df[keep_cols].to_csv(fold_oof_csv_merge, index=False, encoding="utf-8-sig")

            log(logf, f"[saved OOF] {fold_oof_csv_training}")
        else:
            fold_oof_csv_training = ""
            fold_oof_csv_merge = ""

        fold_summary = {
            "fold": fold_num,
            "model_name": model_name,
            "backbone_name": get_backbone_name(model_name),
            "modality": modality,
            "train_exam_units": int(len(train_df)),
            "val_exam_units": int(len(val_df)),
            "train_patients": int(train_df["patient_id"].nunique()),
            "val_patients": int(val_df["patient_id"].nunique()),
            "best_score": float(best_score),
            "best_val_bce": float(best_val_bce),
            "best_val_auc": float(best_val_auc),
            "best_epoch": int(best_epoch),
            "temperature": float(t_star),
            "nll_before_ts": None if nll_before is None else float(nll_before),
            "nll_after_ts": None if nll_after is None else float(nll_after),
            "artifacts": {
                "model_best": model_best_path,
                "checkpoint_last": checkpoint_last_path,
                "metrics_csv": metrics_csv_path,
                "learning_curves_png": learning_curves_png_path,
                "fold_oof_csv": fold_oof_csv_training,
            }
        }
        save_json(os.path.join(train_fold_dir, "fold_summary.json"), fold_summary)

        return {
            "fold": fold_num,
            "best_score": float(best_score),
            "best_val_key": float(best_val_bce),
            "best_val_auc": float(best_val_auc),
            "best_epoch": int(best_epoch),
            "temperature": float(t_star),
            "nll_before": None if nll_before is None else float(nll_before),
            "nll_after": None if nll_after is None else float(nll_after),
        }

    finally:
        try:
            logf.close()
        except Exception:
            pass
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ===================== RUN SUMMARY =====================
def merge_all_fold_oof(per_fold_oof_dir: str, final_oof_csv: str) -> str:
    csvs = []
    if not os.path.isdir(per_fold_oof_dir):
        return ""

    for fn in sorted(os.listdir(per_fold_oof_dir)):
        if fn.endswith("_oof.csv"):
            csvs.append(os.path.join(per_fold_oof_dir, fn))

    if len(csvs) == 0:
        return ""

    dfs = [pd.read_csv(p) for p in csvs]
    all_df = pd.concat(dfs, axis=0, ignore_index=True)
    all_df = all_df.sort_values(["fold", "exam_key"]).reset_index(drop=True)

    ensure_dir(os.path.dirname(final_oof_csv))
    all_df.to_csv(final_oof_csv, index=False, encoding="utf-8-sig")
    return final_oof_csv


def save_training_summary(summary: dict, train_run_dir: str):
    txt_path = os.path.join(train_run_dir, "training_summary.txt")
    json_path = os.path.join(train_run_dir, "summary.json")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("K-FOLD SINGLE-MODE OOF TRAINING SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        cfg = summary["configuration"]
        f.write("CONFIGURATION\n")
        f.write("-" * 40 + "\n")
        f.write(f"Model: {cfg['model_name']} ({cfg['backbone_name']})\n")
        f.write(f"Modality: {cfg['modality']}\n")
        f.write(f"Num folds: {cfg['num_folds']}\n")
        f.write(f"Batch size: {cfg['batch_size']} (grad_accum={cfg.get('grad_accum', 1)}, eff={cfg.get('effective_batch_size', cfg['batch_size'])})\n")
        f.write(f"Epochs: {cfg['num_epochs']} (warmup={cfg.get('warmup_epochs', 0)}, patience={cfg.get('patience', EARLY_STOPPING_PATIENCE)})\n")
        f.write(f"LR: {cfg['lr']}\n")
        f.write(f"Weight decay: {cfg['weight_decay']} (swin_no_wd_pos={cfg.get('swin_no_wd_pos', False)})\n")
        f.write(f"Drop rate: {cfg.get('drop_rate', DROP_RATE)} | Drop path rate: {cfg.get('drop_path_rate', 0.0)}\n")
        f.write(f"Weighted sampler: {cfg['weighted_sampler']}\n")
        f.write(f"Sample weights: {cfg.get('sample_weights')}\n")
        f.write(f"Temperature scaling: {cfg['temperature_scaling']}\n")
        f.write(f"Unfreeze mode: {cfg['unfreeze_mode']}\n")
        f.write(f"Backbone LR mult: {cfg['backbone_lr_mult']}\n")
        f.write(f"LLRD decay: {cfg['llrd_decay']}\n")
        f.write(f"Focal alpha: {cfg['focal_alpha']}\n")
        f.write(f"Focal gamma: {cfg['focal_gamma']}\n")
        f.write(f"Label smoothing: {cfg.get('label_smoothing', 0.0)}\n")
        f.write(f"Augmentations: blur={not cfg.get('no_blur', False)}, crop_scale_min={cfg.get('crop_scale_min', 0.85)}, rotation_deg={cfg.get('rotation_deg', 5.0)}\n")
        f.write(f"Composite BCE lambda: {cfg.get('bce_lambda', COMPOSITE_BCE_LAMBDA)}\n")
        f.write(f"Seed: {cfg.get('seed', RANDOM_SEED)}\n")
        f.write(f"Run tag: {cfg['run_tag']}\n\n")

        f.write("FOLD RESULTS\n")
        f.write("-" * 40 + "\n")
        for r in summary["fold_results"]:
            f.write(
                f"Fold {r['fold']}: "
                f"best_score={r['best_score']:.6f}, "
                f"best_val_bce={r['best_val_key']:.6f}, "
                f"best_val_auc={r['best_val_auc']:.4f}, "
                f"best_epoch={r['best_epoch']}, "
                f"T={r['temperature']:.4f}\n"
            )

        if len(summary["fold_results"]) > 1:
            vals_score = [x["best_score"] for x in summary["fold_results"]]
            vals_bce = [x["best_val_key"] for x in summary["fold_results"]]
            vals_auc = [x["best_val_auc"] for x in summary["fold_results"]]
            f.write("\nAVERAGE PERFORMANCE\n")
            f.write("-" * 40 + "\n")
            f.write(f"comp_score: {np.mean(vals_score):.6f} (±{np.std(vals_score):.6f})\n")
            f.write(f"val_bce: {np.mean(vals_bce):.6f} (±{np.std(vals_bce):.6f})\n")
            f.write(f"val_auc: {np.mean(vals_auc):.4f} (±{np.std(vals_auc):.4f})\n")

        f.write("\n")
        f.write(f"Best fold: {summary['best_fold_num']}\n")
        f.write(f"All folds OOF CSV: {summary['all_folds_oof_csv']}\n")
        f.write(f"Total training time (min): {summary['training_time_minutes']:.2f}\n")

    save_json(json_path, summary)


# ===================== MAIN =====================
def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="swin_tiny",
        choices=["swin_tiny", "vgg16", "efficientnet_b0", "convnext_tiny", "retfound"]
    )
    parser.add_argument(
        "--modality",
        type=str,
        required=True,
        choices=["OCT0", "OCT1", "OCTA3"]
    )
    parser.add_argument("--master_manifest_csv", type=str, default=MASTER_MANIFEST_CSV)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=LR)
    parser.add_argument("--note", type=str, default="", help="Optional note to include in the run tag")
    parser.add_argument("--gamma", type=float, default=None, help="Override FOCAL_LOSS_GAMMA (e.g., 0.0 for BCE)")
    parser.add_argument(
        "--alpha_pos",
        type=float,
        default=None,
        help="Override focal alpha: (0, 1) sets [1-a, a]; 1.0 sets [1.0, 1.0] (unweighted BCE)",
    )
    parser.add_argument("--no_ws", action="store_true", help="Disable WeightedRandomSampler")
    parser.add_argument("--ws_pos", type=float, default=None, help="Override positive class weight in MANUAL_SAMPLE_WEIGHTS")
    # positive class weight "OCT0": 2.9, "OCT1": 2.8, "OCTA3": 2.6
    parser.add_argument("--warmup_epochs", type=int, default=0, help="Linear warmup epochs before cosine decay")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (eff BS = BATCH_SIZE * grad_accum)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Binary label smoothing for train loss only")
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--drop_rate", type=float, default=DROP_RATE)
    parser.add_argument(
        "--drop_path_rate",
        type=float,
        default=0.0,
        help="Stochastic depth rate (swin_tiny / efficientnet_b0 only)",
    )
    parser.add_argument("--llrd_decay", type=float, default=LLRD_DECAY)
    parser.add_argument("--backbone_lr_mult", type=float, default=BACKBONE_LR_MULT)
    parser.add_argument("--bce_lambda", type=float, default=COMPOSITE_BCE_LAMBDA)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--no_blur", action="store_true", help="Disable GaussianBlur in train transforms")
    parser.add_argument("--crop_scale_min", type=float, default=0.85, help="Min scale for RandomResizedCrop")
    parser.add_argument("--rotation_deg", type=float, default=5.0, help="Max degrees for RandomRotation")
    parser.add_argument("--swin_no_wd_pos", action="store_true", help="Exclude pos_embed/rel_pos_bias_table from WD")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--amp_bf16", action="store_true", help="Enable CUDA bfloat16 autocast during training")
    return parser


def main():
    args = build_argparser().parse_args()
    validate_args(args)

    model_name = normalize_model_name(args.model_name)
    modality = args.modality
    focal_alpha, focal_gamma, use_ws, sample_weights = resolve_loss_sampler_cfg(modality, args)

    ws_tag = (
        f"_WSon_{fmt(sample_weights[0])}_{fmt(sample_weights[1])}"
        if use_ws else "_WSoff"
    )

    lr = args.learning_rate
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = load_master_manifest(args.master_manifest_csv, modality=modality)

    train_valid_df = df[df["split_set"] == "train_valid"].copy()
    test_df = df[df["split_set"] == "test"].copy()

    llrd_tag = ""
    if str(UNFREEZE_MODE).upper().startswith("LLRD"):
        llrd_tag = f"_LRMul{fmt(args.backbone_lr_mult)}_LRDec{fmt(args.llrd_decay)}"

    extra_tag = ""
    if args.drop_rate != DROP_RATE:
        extra_tag += f"_DR{fmt(args.drop_rate)}"
    if args.drop_path_rate > 0.0:
        extra_tag += f"_DP{fmt(args.drop_path_rate)}"
    if args.warmup_epochs > 0:
        extra_tag += f"_WU{args.warmup_epochs}"
    if args.grad_accum > 1:
        extra_tag += f"_GA{args.grad_accum}"
    if args.label_smoothing > 0.0:
        extra_tag += f"_LS{fmt(args.label_smoothing)}"
    if args.no_blur:
        extra_tag += "_NoBlur"
    if args.crop_scale_min != 0.85:
        extra_tag += f"_Crp{fmt(args.crop_scale_min)}"
    if args.rotation_deg != 5.0:
        extra_tag += f"_Rot{fmt(args.rotation_deg)}"
    if args.swin_no_wd_pos:
        extra_tag += "_NoPosWD"
    if args.bce_lambda != COMPOSITE_BCE_LAMBDA:
        extra_tag += f"_Lam{fmt(args.bce_lambda)}"
    if args.patience != EARLY_STOPPING_PATIENCE:
        extra_tag += f"_Pat{args.patience}"
    if args.seed != RANDOM_SEED:
        extra_tag += f"_S{args.seed}"

    time_tag = datetime.now().strftime("%m%d_%H%M%S")
    clean_note = re.sub(r"[^A-Za-z0-9._-]+", "_", args.note.strip()).strip("_")
    note_tag = f"{clean_note}_" if clean_note else ""

    run_tag = (
        f"{note_tag}"
        f"{time_tag}_"
        f"{UNFREEZE_MODE}"
        f"_BS{BATCH_SIZE}"
        f"_LR{fmt(lr)}"
        f"_WD{fmt(args.weight_decay)}"
        f"{llrd_tag}"
        f"_FL{fmt(focal_alpha[0])}_{fmt(focal_alpha[1])}_{fmt(focal_gamma)}"
        f"{ws_tag}"
        f"{extra_tag}"
        f"_EP{NUM_EPOCHS}"
    )

    ckpt_run_dir     = os.path.join(CHECKPOINT_ROOT,      model_name, modality, run_tag)
    train_run_dir    = os.path.join(TRAINING_OUTPUT_ROOT, model_name, modality, run_tag)
    oof_run_dir      = os.path.join(OOF_ROOT,             model_name, modality, run_tag)
    per_fold_oof_dir = os.path.join(oof_run_dir, "_per_fold")

    ensure_dir(os.path.join(ckpt_run_dir, "Kfold"))
    ensure_dir(os.path.join(train_run_dir, "Kfold"))
    ensure_dir(oof_run_dir)
    ensure_dir(per_fold_oof_dir)

    run_log = open_log(train_run_dir)

    run_config = {
        "model_name": model_name,
        "backbone_name": get_backbone_name(model_name),
        "modality": modality,
        "master_manifest_csv": args.master_manifest_csv,
        "no_pretrained": bool(args.no_pretrained),
        "batch_size": BATCH_SIZE,
        "grad_accum": int(args.grad_accum),
        "effective_batch_size": int(BATCH_SIZE * args.grad_accum),
        "num_epochs": NUM_EPOCHS,
        "warmup_epochs": int(args.warmup_epochs),
        "lr": float(lr),
        "weight_decay": float(args.weight_decay),
        "swin_no_wd_pos": bool(args.swin_no_wd_pos),
        "grad_clip": GRAD_CLIP,
        "drop_rate": float(args.drop_rate),
        "drop_path_rate": float(args.drop_path_rate),
        "weighted_sampler": use_ws,
        "sample_weights": sample_weights if use_ws else None,
        "temperature_scaling": USE_TEMPERATURE_SCALING,
        "unfreeze_mode": UNFREEZE_MODE,
        "backbone_lr_mult": float(args.backbone_lr_mult),
        "llrd_decay": float(args.llrd_decay),
        "focal_alpha": focal_alpha,
        "focal_gamma": focal_gamma,
        "label_smoothing": float(args.label_smoothing),
        "no_blur": bool(args.no_blur),
        "crop_scale_min": float(args.crop_scale_min),
        "rotation_deg": float(args.rotation_deg),
        "bce_lambda": float(args.bce_lambda),
        "patience": int(args.patience),
        "seed": int(args.seed),
        "train_valid_exam_units": int(len(train_valid_df)),
        "test_exam_units": int(len(test_df)),
        "train_valid_patients": int(train_valid_df["patient_id"].nunique()),
        "test_patients": int(test_df["patient_id"].nunique()),
        "usable_folds": sorted(train_valid_df["fold_id"].astype(int).unique().tolist()),
        "run_tag": run_tag,
        "execute_single_fold": EXECUTE_SINGLE_FOLD,
        "single_fold_index": SINGLE_FOLD_INDEX if EXECUTE_SINGLE_FOLD else None,
    }

    save_json(os.path.join(train_run_dir, "run_config.json"), run_config)
    save_run_config_txt(os.path.join(train_run_dir, "RUN_CONFIG.txt"), run_config)

    log(run_log, f"Loaded manifest: {args.master_manifest_csv}")
    log(run_log, f"Model={model_name}, Modality={modality}")
    log(run_log, f"RunTag={run_tag}")
    log(run_log, f"Train_valid exam units={len(train_valid_df)}, Test exam units={len(test_df)}")

    run_folds = [SINGLE_FOLD_INDEX] if EXECUTE_SINGLE_FOLD else list(range(1, NUM_FOLDS + 1))

    fold_results = []
    t0 = time.time()

    for fold_num in run_folds:
        train_fold_df, val_fold_df, _ = build_fold_dfs(df, fold_id=fold_num)

        print("\n" + "=" * 80)
        print(f"FOLD {fold_num}/{NUM_FOLDS}")
        print("=" * 80)

        log(run_log, f"Fold {fold_num}: train={len(train_fold_df)}, val={len(val_fold_df)}")

        res = train_one_fold(
            fold_num=fold_num,
            train_df=train_fold_df,
            val_df=val_fold_df,
            device=device,
            model_name=model_name,
            modality=modality,
            ckpt_run_dir=ckpt_run_dir,
            train_run_dir=train_run_dir,
            per_fold_oof_dir=per_fold_oof_dir,
            args=args,
        )

        fold_results.append(res)

    # choose best fold by composite score (val_auc - lambda * val_bce)
    best_fold_num = None
    if len(fold_results) > 0:
        best = max(fold_results, key=lambda r: r["best_score"] if "best_score" in r else float("-inf"))
        best_fold_num = best["fold"]

        src_ckpt = os.path.join(ckpt_run_dir, "Kfold", f"fold{best_fold_num}")
        dst_ckpt = os.path.join(ckpt_run_dir, f"Best_fold{best_fold_num}")
        if os.path.exists(dst_ckpt):
            shutil.rmtree(dst_ckpt)
        shutil.copytree(src_ckpt, dst_ckpt)

        src_train = os.path.join(train_run_dir, "Kfold", f"fold{best_fold_num}")
        dst_train = os.path.join(train_run_dir, f"Best_fold{best_fold_num}")
        if os.path.exists(dst_train):
            shutil.rmtree(dst_train)
        shutil.copytree(src_train, dst_train)

    all_folds_oof_csv = merge_all_fold_oof(
        per_fold_oof_dir=per_fold_oof_dir,
        final_oof_csv=os.path.join(oof_run_dir, "all_folds_oof.csv")
    )

    total_min = (time.time() - t0) / 60.0

    summary = {
        "configuration": {
            "model_name": model_name,
            "backbone_name": get_backbone_name(model_name),
            "modality": modality,
            "no_pretrained": bool(args.no_pretrained),
            "num_folds": NUM_FOLDS,
            "batch_size": BATCH_SIZE,
            "grad_accum": int(args.grad_accum),
            "effective_batch_size": int(BATCH_SIZE * args.grad_accum),
            "num_epochs": NUM_EPOCHS,
            "warmup_epochs": int(args.warmup_epochs),
            "lr": float(lr),
            "weight_decay": float(args.weight_decay),
            "swin_no_wd_pos": bool(args.swin_no_wd_pos),
            "drop_rate": float(args.drop_rate),
            "drop_path_rate": float(args.drop_path_rate),
            "weighted_sampler": use_ws,
            "sample_weights": sample_weights if use_ws else None,
            "temperature_scaling": USE_TEMPERATURE_SCALING,
            "unfreeze_mode": UNFREEZE_MODE,
            "backbone_lr_mult": float(args.backbone_lr_mult),
            "llrd_decay": float(args.llrd_decay),
            "focal_alpha": focal_alpha,
            "focal_gamma": focal_gamma,
            "label_smoothing": float(args.label_smoothing),
            "no_blur": bool(args.no_blur),
            "crop_scale_min": float(args.crop_scale_min),
            "rotation_deg": float(args.rotation_deg),
            "bce_lambda": float(args.bce_lambda),
            "patience": int(args.patience),
            "seed": int(args.seed),
            "run_tag": run_tag,
            "execute_single_fold": EXECUTE_SINGLE_FOLD,
            "single_fold_index": SINGLE_FOLD_INDEX if EXECUTE_SINGLE_FOLD else None,
        },
        "fold_results": fold_results,
        "best_fold_num": best_fold_num,
        "all_folds_oof_csv": all_folds_oof_csv,
        "training_time_minutes": total_min,
    }

    save_training_summary(summary, train_run_dir)

    if os.path.exists(per_fold_oof_dir):
        shutil.rmtree(per_fold_oof_dir)

    log(run_log, f"Best fold={best_fold_num}")
    log(run_log, f"All folds OOF CSV={all_folds_oof_csv}")
    log(run_log, f"Total training time={total_min:.2f} min")
    run_log.close()


if __name__ == "__main__":
    main()
