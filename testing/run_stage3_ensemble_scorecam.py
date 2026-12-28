#!/usr/bin/env python3
"""
Stage 3 Locked 3-Seed x 5-Fold Ensemble Score-CAM Visualization (Held-Out Test Set).

Generates publication-ready 300-DPI Score-CAM figures matching the exact 45 locked
checkpoints (15 checkpoints = 3 seeds x 5 folds per modality) used in the held-out
test evaluation:
  1. Paired_Multimodal_TP_FP_FN_TN.png
       4x6 paired panel (OCT0 / OCT1 / OCTA3: Original + Active Score-CAM) for
       representative MetaLR_3Mod_Calib TP, FP, FN, TN exams (4 distinct patients,
       consistent quadrant at both oof_boot95_sens92=0.0442 and oof_youden=0.0786).
  2. Paired_Multimodal_Complementarity.png
       4x6 paired panel illustrating multimodal rescue & false-positive suppression
       across OCT0, OCT1, and OCTA3.
  3. per_modality/{OCT0,OCT1,OCTA3}/
       - ScoreCAM_4x3_panel.png (Original | Class 0 Inactive | Class 1 Active)
       - TP_panel.png, FP_panel.png, FN_panel.png, TN_panel.png
       - individual_images/ (high-res standalone PNGs matching legacy layout)
  4. paired_individual_images/ (standalone PNGs for every paired exam & modality)
  5. scorecam_summary.csv & scorecam_log.txt

Algorithm (Wang et al., CVPRW 2020 + medical imaging corrections from
Swin_focus_scorecam_singlemode.py):
  - Target layer: model.norm (Global LayerNorm after all 4 Swin stages, 7x7x768)
  - Masking baseline: true-black ImageNet-normalized BG = (0 - mean) / std
  - Scoring: calibrated logit s_k = logit(X_k) / T* for class=1 (active),
             and -s_k for class=0 (inactive), computed in a single forward sweep
  - Ensemble aggregation: average per-checkpoint normalized 7x7 CAMs across all
    15 checkpoints -> re-normalize [0,1] -> threshold (0.20) -> bicubic upsample.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit as sigmoid

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

PROJECT_ROOT = os.environ.get(
    "MCNV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training"))
from Swin_model_factory import create_model  # noqa: E402

MANIFEST_PATH = os.path.join(
    PROJECT_ROOT, "outputs", "manifests", "master_split", "master_manifest_paired_5fold.csv"
)
CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints", "swin_tiny")
TRAIN_ROOT = os.path.join(PROJECT_ROOT, "outputs", "training", "swin_tiny")
TEST_OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "final_test_evaluation_stage3", "ens_3seed")
SCORECAM_OUT = os.path.join(TEST_OUT_ROOT, "scorecam")

IMG_SIZE = 224
OVERLAY_ALPHA = 0.50
COLORMAP = "jet"
CAM_THRESHOLD = 0.20
BATCH_SIZE_SCORECAM = 128
FIG_DPI = 300
CLASS_NAMES = ["inactive", "active"]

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

PATH_COL = {
    "OCT0": "oct0_image_path",
    "OCT1": "oct1_image_path",
    "OCTA3": "octa3_image_path",
}

# Curated clinically representative held-out test cases (distinct patients for core quadrants)
PAIRED_CORE_CASES = [
    ("TP", "6007880_OD_20161221", "Concordant Active TP"),
    ("FP", "2648007_OS_20210922", "Structural OCT FP (OCTA3 No-Flow)"),
    ("FN", "3253750_OS_20161226", "Off-Axis Active FN (OCT1 Detected)"),
    ("TN", "3494273_OS_20220609", "Concordant Inactive TN"),
]

PAIRED_COMPLEMENTARITY_CASES = [
    ("RESCUE_1", "5295083_OD_20161013", "OCTA3+OCT1 Rescue (OCT0 Low -> Meta TP)"),
    ("RESCUE_2", "6007880_OD_20170801", "OCT1 Vertical Rescue (OCT0/OCTA3 Low -> Meta TP)"),
    ("RESCUE_3", "6124713_OD_20181030", "OCTA3 Flow Rescue (OCT1 Missed -> Meta TP)"),
    ("FP_SUPP",  "3494273_OS_20180910", "Multimodal FP Suppression (3 Base FPs -> Meta TN)"),
]

# Per-modality canonical TP/FP/FN/TN at each modality's OOF-locked Youden threshold
PER_MODALITY_CASES = {
    "OCT0": {
        "TP": "6007880_OD_20161221",
        "FP": "2648007_OS_20210922",
        "FN": "3253750_OS_20161226",
        "TN": "3253750_OS_20210426",
    },
    "OCT1": {
        "TP": "3676329_OD_20171128",
        "FP": "1443067_OS_20180213",
        "FN": "6124713_OD_20180622",
        "TN": "3494273_OS_20220609",
    },
    "OCTA3": {
        "TP": "3676329_OD_20171128",
        "FP": "3494273_OS_20181108",
        "FN": "6007880_OD_20170801",
        "TN": "2648007_OS_20210922",
    },
}


def log_print(logf, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logf is not None:
        logf.write(line + "\n")
        logf.flush()


def get_test_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _to_spatial(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()  # [B,H,W,C] -> [B,C,H,W]
    if tensor.ndim == 3:
        B, N, C = tensor.shape
        H = W = int(N ** 0.5)
        assert H * W == N, f"N={N} is not a perfect square"
        return tensor.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unexpected tensor shape: {tensor.shape}")


class SwinScoreCAMDualClass:
    """
    Exact Score-CAM for Swin-Tiny computing BOTH class-0 (inactive) and class-1 (active)
    heatmaps in a SINGLE 768-mask forward pass (bit-for-bit identical to running twice,
    2x faster).
    """

    def __init__(self, model: nn.Module, device: torch.device, batch_size: int = BATCH_SIZE_SCORECAM):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self._activations: Optional[torch.Tensor] = None
        self._hook = model.norm.register_forward_hook(
            lambda m, i, o: setattr(self, "_activations", o.detach())
        )
        self._bg = torch.tensor(
            [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
            dtype=torch.float32,
            device=device,
        ).view(1, 3, 1, 1)

    def remove_hooks(self) -> None:
        self._hook.remove()

    @torch.no_grad()
    def compute_lowres_cams(
        self, img_tensor: torch.Tensor, temperature: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Returns:
          cam0_lr : [Hf, Wf] normalized [0,1] feature-map CAM for class 0 (inactive)
          cam1_lr : [Hf, Wf] normalized [0,1] feature-map CAM for class 1 (active)
          logit_cal : float  logit(full_img) / T*
        """
        self.model.eval()
        self._activations = None
        logit = self.model(img_tensor)  # [1, 1]
        assert self._activations is not None, "model.norm hook did not fire"

        A = _to_spatial(self._activations)[0]  # [C, Hf, Wf]
        C, Hf, Wf = A.shape
        T = max(float(temperature), 1e-6)
        logit_cal = float((logit[0, 0] / T).item())

        A_min = A.flatten(1).min(dim=1).values.view(C, 1, 1)
        A_max = A.flatten(1).max(dim=1).values.view(C, 1, 1)
        A_norm = (A - A_min) / (A_max - A_min + 1e-8)

        masks = F.interpolate(
            A_norm.unsqueeze(1),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )  # [C, 1, H, W]

        scores_pos = torch.empty(C, dtype=torch.float32, device=self.device)
        for start in range(0, C, self.batch_size):
            end = min(start + self.batch_size, C)
            m_batch = masks[start:end]
            masked_inputs = img_tensor * m_batch + self._bg * (1.0 - m_batch)
            logits_batch = self.model(masked_inputs)[:, 0]
            scores_pos[start:end] = logits_batch / T

        def _cam_from_scores(sc: torch.Tensor) -> np.ndarray:
            w = torch.softmax(sc, dim=0)
            cam = F.relu((w.view(C, 1, 1) * A).sum(dim=0))
            cmin, cmax = cam.min(), cam.max()
            if cmax > cmin:
                cam = (cam - cmin) / (cmax - cmin + 1e-8)
            return cam.cpu().numpy().astype(np.float32)

        cam1_lr = _cam_from_scores(scores_pos)
        cam0_lr = _cam_from_scores(-scores_pos)
        return cam0_lr, cam1_lr, logit_cal


def postprocess_ensemble_cam(cams_lr: List[np.ndarray], threshold: float = CAM_THRESHOLD) -> Tuple[np.ndarray, float]:
    """
    Average per-checkpoint normalized 7x7 CAMs -> re-normalize [0,1] -> threshold ->
    bicubic upsample to IMG_SIZE x IMG_SIZE. Also returns mean spatial std across checkpoints.
    """
    stack = np.stack(cams_lr, axis=0)  # [N_ckpt, 7, 7]
    spatial_std_mean = float(stack.std(axis=0).mean())
    cam = stack.mean(axis=0)
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
    if threshold > 0.0:
        cam = cam * (cam >= threshold).astype(np.float32)
    cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)  # [1, 1, 7, 7]
    cam_up = F.interpolate(
        cam_t, size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False
    )[0, 0].numpy()
    return np.clip(cam_up, 0.0, 1.0).astype(np.float32), spatial_std_mean


def overlay_heatmap(
    orig_pil: Image.Image,
    cam: np.ndarray,
    alpha: float = OVERLAY_ALPHA,
    colormap: str = COLORMAP,
) -> np.ndarray:
    img_np = np.array(
        orig_pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).convert("RGB"),
        dtype=np.float32,
    ) / 255.0
    heatmap = plt.get_cmap(colormap)(cam)[..., :3].astype(np.float32)
    return np.clip((1.0 - alpha) * img_np + alpha * heatmap, 0.0, 1.0)


def load_locked_checkpoint(
    modality: str, seed: int, fold: int, device: torch.device
) -> Tuple[nn.Module, float]:
    run_tag = LOCKED_RUNS[modality][seed]
    ckpt_path = os.path.join(CKPT_ROOT, modality, run_tag, "Kfold", f"fold{fold}", "model_best.pth")
    summary_path = os.path.join(TRAIN_ROOT, modality, run_tag, "summary.json")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = raw.get("model_state_dict", raw.get("state_dict", raw))
    temp = float(raw.get("temperature", 1.0))

    # Cross-check temperature against summary.json
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            s = json.load(f)
        for fd in s.get("folds", []):
            if int(fd.get("fold", -1)) == fold:
                t_sum = float(fd.get("temperature", temp))
                assert abs(temp - t_sum) < 1e-4, f"Temp mismatch {modality} s{seed} f{fold}: {temp} vs {t_sum}"
                break

    model = create_model("swin_tiny", num_classes=1, pretrained=False, drop_rate=0.2)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, temp


def _set_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": FIG_DPI,
        "savefig.dpi": FIG_DPI,
    })


def save_single_1x3_panel(
    orig_pil: Image.Image,
    cam0: np.ndarray,
    cam1: np.ndarray,
    quadrant: str,
    modality: str,
    exam_key: str,
    gt: int,
    pred: int,
    prob_mod: float,
    prob_meta: float,
    thr_mod: float,
    out_path: str,
) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    fig.suptitle(
        f"{modality} {quadrant} | {exam_key} | GT={CLASS_NAMES[gt]}  Pred={CLASS_NAMES[pred]} (@{thr_mod:.3f})\n"
        f"P({modality})={prob_mod:.3f}  |  P(MetaLR)={prob_meta:.3f}  |  15-ckpt Ensemble Score-CAM",
        fontsize=11, fontweight="bold",
    )
    axes[0].imshow(np.array(orig_pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).convert("RGB")))
    axes[0].set_title("Original", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay_heatmap(orig_pil, cam0))
    axes[1].set_title("Score-CAM\nClass 0 (inactive)", fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay_heatmap(orig_pil, cam1))
    axes[2].set_title("Score-CAM\nClass 1 (active)", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_path, bbox_inches="tight", dpi=FIG_DPI)
    plt.close(fig)


def save_modality_4x3_panel(
    samples: Dict[str, dict],
    modality: str,
    thr_mod: float,
    out_path: str,
) -> None:
    _set_style()
    row_keys = ["TP", "FP", "FN", "TN"]
    fig, axes = plt.subplots(4, 3, figsize=(11.5, 15.2))
    fig.suptitle(
        f"Ensemble Score-CAM (3 Seeds x 5 Folds) -- Swin-Tiny / {modality} (Held-Out Test)\n"
        f"Quadrants defined at OOF-locked Youden threshold = {thr_mod:.4f}",
        fontsize=13, fontweight="bold",
    )
    col_titles = [
        "Original",
        "Score-CAM: Class 0 (inactive)",
        "Score-CAM: Class 1 (active)",
    ]
    for r, key in enumerate(row_keys):
        d = samples[key]
        for c in range(3):
            ax = axes[r, c]
            ax.axis("off")
            if c == 0:
                ax.imshow(np.array(d["orig_pil"].resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).convert("RGB")))
                title_top = f"{col_titles[c]}\n" if r == 0 else ""
                ax.set_title(
                    f"{title_top}{key}: {d['exam_key']}\n"
                    f"GT={CLASS_NAMES[d['gt']]}  Pred={CLASS_NAMES[d['pred']]}  P({modality})={d['prob_mod']:.3f}",
                    fontsize=9.5, fontweight="bold", pad=4,
                )
            elif c == 1:
                ax.imshow(overlay_heatmap(d["orig_pil"], d["cam0"]))
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=11, fontweight="bold", pad=8)
            else:
                ax.imshow(overlay_heatmap(d["orig_pil"], d["cam1"]))
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=11, fontweight="bold", pad=8)

    # Shared colorbar on the right
    sm = ScalarMappable(cmap=plt.get_cmap(COLORMAP), norm=Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.70])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Normalized Ensemble Score-CAM Intensity", fontsize=10, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 0.90, 0.94])
    plt.savefig(out_path, bbox_inches="tight", dpi=FIG_DPI)
    plt.close(fig)


def save_paired_multimodal_panel(
    case_specs: List[Tuple[str, str, str]],
    results_map: Dict[Tuple[str, str], dict],
    pred_df: pd.DataFrame,
    meta_thrs: Dict[str, float],
    mod_thrs_youden: Dict[str, float],
    mod_thrs_boot95: Dict[str, float],
    suptitle: str,
    subtitle: str,
    out_path: str,
) -> None:
    """
    4 rows x 6 cols paired multimodal figure:
      Col 0: OCT0 Original   | Col 1: OCT0 Active CAM
      Col 2: OCT1 Original   | Col 3: OCT1 Active CAM
      Col 4: OCTA3 Original  | Col 5: OCTA3 Active CAM
    """
    _set_style()
    n_rows = len(case_specs)
    fig, axes = plt.subplots(n_rows, 6, figsize=(19.5, 3.65 * n_rows + 1.2))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(suptitle, fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.955, subtitle, ha="center", va="top", fontsize=10.5, color="#333333")

    col_headers = [
        "OCT0 (Horizontal)\nOriginal",
        "OCT0\nActive Score-CAM",
        "OCT1 (Vertical)\nOriginal",
        "OCT1\nActive Score-CAM",
        "OCTA3 (En-face)\nOriginal",
        "OCTA3\nActive Score-CAM",
    ]
    mods = ["OCT0", "OCT1", "OCTA3"]
    t_b95 = meta_thrs["oof_boot95_sens92"]
    t_ydn = meta_thrs["oof_youden"]

    for r, (tag, exam_key, desc) in enumerate(case_specs):
        row_meta = pred_df.loc[pred_df["exam_key"] == exam_key].iloc[0]
        gt = int(row_meta["y_true"])
        p_meta = float(row_meta["prob_MetaLR_3Mod_Calib"])
        pred_b95 = int(p_meta >= t_b95)
        pred_ydn = int(p_meta >= t_ydn)

        row_label = (
            f"{tag}\n{exam_key}\n"
            f"GT: {CLASS_NAMES[gt].upper()}\n"
            f"MetaLR: {p_meta:.3f}\n"
            f"@boot95 ({t_b95:.3f}): {CLASS_NAMES[pred_b95].upper()}\n"
            f"@Youden ({t_ydn:.3f}): {CLASS_NAMES[pred_ydn].upper()}\n"
            f"({desc})"
        )

        for m_idx, mod in enumerate(mods):
            d = results_map[(mod, exam_key)]
            orig_rgb = np.array(d["orig_pil"].resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).convert("RGB"))
            ov_active = overlay_heatmap(d["orig_pil"], d["cam1"])
            p_mod = float(row_meta[f"prob_{mod}"])
            flag_ydn = "+" if p_mod >= mod_thrs_youden[mod] else "-"
            flag_b95 = "+" if p_mod >= mod_thrs_boot95[mod] else "-"

            ax_orig = axes[r, 2 * m_idx]
            ax_cam = axes[r, 2 * m_idx + 1]

            ax_orig.imshow(orig_rgb)
            ax_orig.axis("off")
            if r == 0:
                ax_orig.set_title(col_headers[2 * m_idx], fontsize=10.5, fontweight="bold", pad=8)

            ax_cam.imshow(ov_active)
            ax_cam.axis("off")
            cam_caption = f"P({mod})={p_mod:.3f} [Ydn:{flag_ydn} / B95:{flag_b95}]"
            if r == 0:
                ax_cam.set_title(f"{col_headers[2 * m_idx + 1]}\n{cam_caption}", fontsize=9.8, fontweight="bold", pad=6)
            else:
                ax_cam.set_title(cam_caption, fontsize=9.3, fontweight="bold", pad=4)

        # Place row annotation cleanly to the left of column 0
        pos0 = axes[r, 0].get_position()
        axes[r, 0].text(
            -0.08, 0.5, row_label,
            transform=axes[r, 0].transAxes,
            ha="right", va="center", fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F9", edgecolor="#AAB4C0", linewidth=0.9),
        )

    # Colorbar on far right
    sm = ScalarMappable(cmap=plt.get_cmap(COLORMAP), norm=Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.935, 0.14, 0.013, 0.72])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Ensemble Score-CAM (Active)", fontsize=10, fontweight="bold")

    plt.subplots_adjust(left=0.175, right=0.92, top=0.90, bottom=0.04, wspace=0.07, hspace=0.22)
    plt.savefig(out_path, bbox_inches="tight", dpi=FIG_DPI)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    os.makedirs(SCORECAM_OUT, exist_ok=True)
    paired_ind_dir = os.path.join(SCORECAM_OUT, "paired_individual_images")
    os.makedirs(paired_ind_dir, exist_ok=True)

    log_path = os.path.join(SCORECAM_OUT, "scorecam_log.txt")
    logf = open(log_path, "w", buffering=1, encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_print(logf, "=" * 72)
    log_print(logf, "STAGE 3 ENSEMBLE SCORE-CAM (3 SEEDS x 5 FOLDS = 15 CKPTS / MODALITY)")
    log_print(logf, "=" * 72)
    log_print(logf, f"Device           : {device}")
    if device.type == "cuda":
        log_print(logf, f"GPU              : {torch.cuda.get_device_name(0)}")
    log_print(logf, f"Output root      : {SCORECAM_OUT}")
    log_print(logf, f"Target layer     : model.norm (7x7x768)")
    log_print(logf, f"Batch size       : {BATCH_SIZE_SCORECAM}  |  CAM_THRESHOLD={CAM_THRESHOLD}")
    log_print(logf, f"Overlay          : alpha={OVERLAY_ALPHA}, cmap={COLORMAP}, DPI={FIG_DPI}")

    # Load held-out predictions, thresholds, and manifest paths
    pred_df = pd.read_csv(os.path.join(TEST_OUT_ROOT, "heldout_test_predictions.csv"))
    thr_df = pd.read_csv(os.path.join(TEST_OUT_ROOT, "test_threshold_metrics_oof_locked.csv"))
    man_df = pd.read_csv(MANIFEST_PATH)
    pred_df = pred_df.merge(
        man_df[["exam_key", "oct0_image_path", "oct1_image_path", "octa3_image_path"]],
        on="exam_key",
        how="left",
    )

    def _get_thr(model: str, rule: str) -> float:
        sub = thr_df[(thr_df["model"] == model) & (thr_df["threshold_rule"] == rule)]
        return float(sub["threshold"].iloc[0])

    meta_thrs = {
        "oof_boot95_sens92": _get_thr("MetaLR_3Mod_Calib", "oof_boot95_sens92"),
        "oof_youden": _get_thr("MetaLR_3Mod_Calib", "oof_youden"),
        "oof_max_f1": _get_thr("MetaLR_3Mod_Calib", "oof_max_f1"),
        "fixed_0.50": 0.50,
    }
    mod_thrs_youden = {m: _get_thr(m, "oof_youden") for m in ["OCT0", "OCT1", "OCTA3"]}
    mod_thrs_boot95 = {m: _get_thr(m, "oof_boot95_sens92") for m in ["OCT0", "OCT1", "OCTA3"]}

    log_print(logf, f"MetaLR thresholds: boot95={meta_thrs['oof_boot95_sens92']:.4f}, youden={meta_thrs['oof_youden']:.4f}")
    log_print(logf, f"Modality Youden  : { {k: round(v, 4) for k, v in mod_thrs_youden.items()} }")

    # Collect unique exam_keys needed per modality
    exams_by_mod: Dict[str, List[str]] = {"OCT0": [], "OCT1": [], "OCTA3": []}
    for _, ek, _ in PAIRED_CORE_CASES + PAIRED_COMPLEMENTARITY_CASES:
        for mod in ["OCT0", "OCT1", "OCTA3"]:
            if ek not in exams_by_mod[mod]:
                exams_by_mod[mod].append(ek)
    for mod, qmap in PER_MODALITY_CASES.items():
        for ek in qmap.values():
            if ek not in exams_by_mod[mod]:
                exams_by_mod[mod].append(ek)

    total_pairs = sum(len(v) for v in exams_by_mod.values())
    log_print(logf, f"Unique (modality, exam_key) pairs to compute: {total_pairs} "
                    f"({ {k: len(v) for k, v in exams_by_mod.items()} })")

    tfm = get_test_transform()
    results_map: Dict[Tuple[str, str], dict] = {}
    max_prob_diff = 0.0

    # Outer loop: modality -> preload images -> 15 checkpoints (loaded once each!)
    for mod in ["OCT0", "OCT1", "OCTA3"]:
        mod_t0 = time.time()
        eks = exams_by_mod[mod]
        img_col = PATH_COL[mod]

        # Preload PIL images and tensors for this modality
        orig_pils: Dict[str, Image.Image] = {}
        img_paths: Dict[str, str] = {}
        img_tensors: Dict[str, torch.Tensor] = {}
        for ek in eks:
            row = pred_df.loc[pred_df["exam_key"] == ek].iloc[0]
            ip = str(row[img_col])
            if not os.path.isfile(ip):
                raise FileNotFoundError(f"Missing image for {mod} {ek}: {ip}")
            pil = Image.open(ip).convert("RGB")
            orig_pils[ek] = pil
            img_paths[ek] = ip
            img_tensors[ek] = tfm(pil).unsqueeze(0).to(device)

        cam0_accum: Dict[str, List[np.ndarray]] = {ek: [] for ek in eks}
        cam1_accum: Dict[str, List[np.ndarray]] = {ek: [] for ek in eks}
        logit_accum: Dict[str, List[float]] = {ek: [] for ek in eks}

        log_print(logf, "-" * 72)
        log_print(logf, f"[{mod}] Running 15-checkpoint ensemble Score-CAM over {len(eks)} images...")
        ckpt_idx = 0
        for seed in [42, 100, 2026]:
            for fold in range(1, 6):
                ckpt_idx += 1
                model, temp = load_locked_checkpoint(mod, seed, fold, device)
                engine = SwinScoreCAMDualClass(model, device, batch_size=BATCH_SIZE_SCORECAM)
                for ek in eks:
                    c0_lr, c1_lr, lcal = engine.compute_lowres_cams(img_tensors[ek], temp)
                    cam0_accum[ek].append(c0_lr)
                    cam1_accum[ek].append(c1_lr)
                    logit_accum[ek].append(lcal)
                engine.remove_hooks()
                del model
                if ckpt_idx % 5 == 0:
                    log_print(logf, f"  [{mod}] Completed {ckpt_idx}/15 checkpoints (seed={seed}, fold={fold}) "
                                    f"elapsed={time.time() - mod_t0:.1f}s")

        # Aggregate across all 15 checkpoints & verify calibrated ensemble probability
        for ek in eks:
            cam0_up, cam0_std = postprocess_ensemble_cam(cam0_accum[ek], CAM_THRESHOLD)
            cam1_up, cam1_std = postprocess_ensemble_cam(cam1_accum[ek], CAM_THRESHOLD)
            mean_logit_cal = float(np.mean(logit_accum[ek]))
            prob_recomputed = float(sigmoid(mean_logit_cal))

            row = pred_df.loc[pred_df["exam_key"] == ek].iloc[0]
            prob_csv = float(row[f"prob_{mod}"])
            diff = abs(prob_recomputed - prob_csv)
            max_prob_diff = max(max_prob_diff, diff)
            assert diff < 1e-3, f"Prob mismatch for {mod} {ek}: recomputed={prob_recomputed} vs csv={prob_csv}"

            results_map[(mod, ek)] = {
                "modality": mod,
                "exam_key": ek,
                "patient_id": str(row["patient_id"]),
                "img_path": img_paths[ek],
                "filename": os.path.basename(img_paths[ek]),
                "orig_pil": orig_pils[ek],
                "cam0": cam0_up,
                "cam1": cam1_up,
                "cam0_ckpt_std": cam0_std,
                "cam1_ckpt_std": cam1_std,
                "gt": int(row["y_true"]),
                "logit_cal": mean_logit_cal,
                "prob_mod": prob_csv,
                "prob_recomputed": prob_recomputed,
                "prob_diff": diff,
                "prob_meta": float(row["prob_MetaLR_3Mod_Calib"]),
            }

        log_print(logf, f"[{mod}] Finished {len(eks)} images x 15 ckpts in {time.time() - mod_t0:.1f}s "
                        f"(max |prob_recomp - prob_csv| = {max_prob_diff:.2e})")

    # ------------------------------------------------------------------
    # Save Paired Multimodal Panels + Paired Standalone 300-DPI PNGs
    # ------------------------------------------------------------------
    log_print(logf, "-" * 72)
    log_print(logf, "Saving Paired Multimodal Panels & standalone PNGs...")

    paired_core_path = os.path.join(SCORECAM_OUT, "Paired_Multimodal_TP_FP_FN_TN.png")
    save_paired_multimodal_panel(
        PAIRED_CORE_CASES,
        results_map,
        pred_df,
        meta_thrs,
        mod_thrs_youden,
        mod_thrs_boot95,
        suptitle="Paired Multimodal Ensemble Score-CAM -- MetaLR_3Mod_Calib TP / FP / FN / TN (Held-Out Test)",
        subtitle=(
            "15-checkpoint (3 seeds x 5 folds) Score-CAM per modality (model.norm, true-black BG, thr=0.20)  |  "
            "Quadrants identical at both OOF-locked boot95 (0.0442) & Youden (0.0786)"
        ),
        out_path=paired_core_path,
    )
    log_print(logf, f"  Saved -> {paired_core_path}")

    paired_comp_path = os.path.join(SCORECAM_OUT, "Paired_Multimodal_Complementarity.png")
    save_paired_multimodal_panel(
        PAIRED_COMPLEMENTARITY_CASES,
        results_map,
        pred_df,
        meta_thrs,
        mod_thrs_youden,
        mod_thrs_boot95,
        suptitle="Paired Multimodal Ensemble Score-CAM -- Cross-Modality Rescue & FP Suppression (Held-Out Test)",
        subtitle=(
            "Demonstrates off-axis lesion rescue by OCT1 / OCTA3 and multimodal suppression of single-modality false positives  |  "
            "[Ydn / B95] = single-modality call (+/-) at OOF Youden / boot95"
        ),
        out_path=paired_comp_path,
    )
    log_print(logf, f"  Saved -> {paired_comp_path}")

    # Save standalone paired images for paper layout
    for panel_name, specs in [("core", PAIRED_CORE_CASES), ("complementarity", PAIRED_COMPLEMENTARITY_CASES)]:
        sub_dir = os.path.join(paired_ind_dir, panel_name)
        os.makedirs(sub_dir, exist_ok=True)
        for tag, ek, _ in specs:
            for mod in ["OCT0", "OCT1", "OCTA3"]:
                d = results_map[(mod, ek)]
                orig_224 = d["orig_pil"].resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                orig_224.save(os.path.join(sub_dir, f"{tag}_{ek}_{mod}_0_original.png"))
                plt.imsave(
                    os.path.join(sub_dir, f"{tag}_{ek}_{mod}_1_class0_inactive.png"),
                    overlay_heatmap(d["orig_pil"], d["cam0"]),
                )
                plt.imsave(
                    os.path.join(sub_dir, f"{tag}_{ek}_{mod}_2_class1_active.png"),
                    overlay_heatmap(d["orig_pil"], d["cam1"]),
                )

    # ------------------------------------------------------------------
    # Save Per-Modality 4x3 Panels, 1x3 Quadrant Panels, and Individual PNGs
    # ------------------------------------------------------------------
    log_print(logf, "-" * 72)
    log_print(logf, "Saving Per-Modality 4x3 Panels, 1x3 Quadrant Panels, and Individual PNGs...")
    for mod in ["OCT0", "OCT1", "OCTA3"]:
        mod_dir = os.path.join(SCORECAM_OUT, "per_modality", mod)
        ind_dir = os.path.join(mod_dir, "individual_images")
        os.makedirs(ind_dir, exist_ok=True)
        thr_m = mod_thrs_youden[mod]

        samples_for_4x3 = {}
        for q, ek in PER_MODALITY_CASES[mod].items():
            d = dict(results_map[(mod, ek)])
            pred_m = int(d["prob_mod"] >= thr_m)
            d["pred"] = pred_m
            # Verify quadrant matches expectation
            expected_q = ("T" if pred_m == d["gt"] else "F") + ("P" if pred_m == 1 else "N")
            assert expected_q == q, f"Quadrant mismatch for {mod} {ek}: expected {q}, got {expected_q}"
            samples_for_4x3[q] = d

            # 1x3 panel
            save_single_1x3_panel(
                d["orig_pil"], d["cam0"], d["cam1"],
                quadrant=q, modality=mod, exam_key=ek,
                gt=d["gt"], pred=pred_m,
                prob_mod=d["prob_mod"], prob_meta=d["prob_meta"],
                thr_mod=thr_m,
                out_path=os.path.join(mod_dir, f"{q}_panel.png"),
            )

            # Standalone individual PNGs (matching SaveIndivpic_Swin_focus_scorecam_singlemode.py naming)
            base_name = os.path.splitext(d["filename"])[0]
            d["orig_pil"].resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR).save(
                os.path.join(ind_dir, f"{q}_0_original_{base_name}.png")
            )
            plt.imsave(
                os.path.join(ind_dir, f"{q}_1_class0_inactive_{base_name}.png"),
                overlay_heatmap(d["orig_pil"], d["cam0"]),
            )
            plt.imsave(
                os.path.join(ind_dir, f"{q}_2_class1_active_{base_name}.png"),
                overlay_heatmap(d["orig_pil"], d["cam1"]),
            )

        p4x3 = os.path.join(mod_dir, "ScoreCAM_4x3_panel.png")
        save_modality_4x3_panel(samples_for_4x3, mod, thr_m, p4x3)
        log_print(logf, f"  [{mod}] Saved 4x3 + 4x(1x3) + 12 individual PNGs -> {mod_dir}")

    # ------------------------------------------------------------------
    # Save Summary CSV
    # ------------------------------------------------------------------
    summary_rows = []
    # Map exam_key -> panel roles
    role_map: Dict[Tuple[str, str], List[str]] = {}
    for tag, ek, desc in PAIRED_CORE_CASES:
        for mod in ["OCT0", "OCT1", "OCTA3"]:
            role_map.setdefault((mod, ek), []).append(f"Paired_Core:{tag}")
    for tag, ek, desc in PAIRED_COMPLEMENTARITY_CASES:
        for mod in ["OCT0", "OCT1", "OCTA3"]:
            role_map.setdefault((mod, ek), []).append(f"Paired_Comp:{tag}")
    for mod, qmap in PER_MODALITY_CASES.items():
        for q, ek in qmap.items():
            role_map.setdefault((mod, ek), []).append(f"PerMod_{mod}:{q}")

    for (mod, ek), d in sorted(results_map.items()):
        summary_rows.append({
            "modality": mod,
            "exam_key": ek,
            "patient_id": d["patient_id"],
            "panel_roles": "; ".join(role_map.get((mod, ek), [])),
            "gt_label": d["gt"],
            "gt_class": CLASS_NAMES[d["gt"]],
            "prob_modality_csv": round(d["prob_mod"], 6),
            "prob_modality_recomputed": round(d["prob_recomputed"], 6),
            "prob_abs_diff": float(f"{d['prob_diff']:.2e}"),
            "logit_cal_mean15": round(d["logit_cal"], 6),
            "prob_MetaLR_3Mod_Calib": round(d["prob_meta"], 6),
            "pred_mod_youden": int(d["prob_mod"] >= mod_thrs_youden[mod]),
            "pred_mod_boot95": int(d["prob_mod"] >= mod_thrs_boot95[mod]),
            "pred_meta_youden": int(d["prob_meta"] >= meta_thrs["oof_youden"]),
            "pred_meta_boot95": int(d["prob_meta"] >= meta_thrs["oof_boot95_sens92"]),
            "cam0_max": round(float(d["cam0"].max()), 4),
            "cam1_max": round(float(d["cam1"].max()), 4),
            "cam0_ckpt_spatial_std": round(d["cam0_ckpt_std"], 4),
            "cam1_ckpt_spatial_std": round(d["cam1_ckpt_std"], 4),
            "filename": d["filename"],
            "image_path": d["img_path"],
        })

    csv_out = os.path.join(SCORECAM_OUT, "scorecam_summary.csv")
    pd.DataFrame(summary_rows).to_csv(csv_out, index=False, encoding="utf-8-sig")

    total_sec = time.time() - t_start
    log_print(logf, "=" * 72)
    log_print(logf, f"ALL STAGE 3 ENSEMBLE SCORE-CAM OUTPUTS COMPLETE in {total_sec:.1f}s")
    log_print(logf, f"Max |prob_recomputed - prob_csv| = {max_prob_diff:.2e}")
    log_print(logf, f"Summary CSV: {csv_out}")
    log_print(logf, "=" * 72)
    logf.close()


if __name__ == "__main__":
    main()
