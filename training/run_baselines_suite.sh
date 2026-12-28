#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MCNV_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PY="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
MANIFEST="${ROOT}/outputs/manifests/master_split/master_manifest_paired_5fold.csv"
TRAIN_SINGLE="${ROOT}/training/Swin_train_singlemode_oof.py"
TRAIN_E2E="${ROOT}/training/train_e2e_swin_midfusion_oof.py"
EVAL_ALL="${ROOT}/testing/eval_all_baselines_paired.py"

COMMON="--master_manifest_csv ${MANIFEST} --no_ws --gamma 2.0 --alpha_pos 0.5 --weight_decay 0.05 --drop_rate 0.2 --crop_scale_min 0.85 --rotation_deg 5.0 --bce_lambda 0.25 --patience 20 --seed 42"

echo "========================================================================"
echo "PAIRED BASELINES SUITE START: $(date)"
echo "Manifest: ${MANIFEST}"
echo "========================================================================"

# 1. EfficientNet-B0 (fastest CNN baseline: 3 modalities x 5 folds)
for MOD in OCT0 OCT1 OCTA3; do
  echo ""
  echo ">>> [1/5] EfficientNet-B0 | ${MOD} | $(date)"
  "${PY}" "${TRAIN_SINGLE}" \
    --model_name efficientnet_b0 --modality "${MOD}" ${COMMON} \
    --learning_rate 0.0015 --backbone_lr_mult 0.2 --llrd_decay 0.90 \
    --drop_path_rate 0.1 --warmup_epochs 3 \
    --note "PairedBase_EffB0_${MOD}"
done

# 2. ConvNeXt-Tiny (modern ConvNet, 27.8M params = Swin-Tiny match)
for MOD in OCT0 OCT1 OCTA3; do
  echo ""
  echo ">>> [2/5] ConvNeXt-Tiny | ${MOD} | $(date)"
  "${PY}" "${TRAIN_SINGLE}" \
    --model_name convnext_tiny --modality "${MOD}" ${COMMON} \
    --learning_rate 0.001 --backbone_lr_mult 0.1 --llrd_decay 0.85 \
    --drop_path_rate 0.1 --warmup_epochs 3 \
    --note "PairedBase_ConvNeXtT_${MOD}"
done

# 3. VGG16 (classic CNN baseline)
for MOD in OCT0 OCT1 OCTA3; do
  echo ""
  echo ">>> [3/5] VGG16 | ${MOD} | $(date)"
  "${PY}" "${TRAIN_SINGLE}" \
    --model_name vgg16 --modality "${MOD}" ${COMMON} \
    --learning_rate 0.0005 --backbone_lr_mult 0.1 --llrd_decay 0.85 \
    --warmup_epochs 3 \
    --note "PairedBase_VGG16_${MOD}"
done

# 4. E2E 3-Branch Swin-Tiny Mid-Level Cross-Attention + Concatenation Fusion
echo ""
echo ">>> [4/5] E2E 3-Branch Swin-Tiny CrossAttn+Concat Fusion | $(date)"
"${PY}" "${TRAIN_E2E}" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate 0.001 --backbone_lr_mult 0.1 --llrd_decay 0.85 \
  --weight_decay 0.05 --drop_rate 0.2 --drop_path_rate 0.1 \
  --warmup_epochs 3 --batch_size 16 --num_epochs 100 --patience 20 \
  --bce_lambda 0.25 --seed 42 --amp_bf16 \
  --note "PairedBase_E2E_Swin_CrossAttnConcat"

# 5. RETFound-OCT (ViT-Large ophthalmic foundation model, 303M, BF16 AMP)
for MOD in OCT0 OCT1 OCTA3; do
  echo ""
  echo ">>> [5/5] RETFound-OCT | ${MOD} | $(date)"
  "${PY}" "${TRAIN_SINGLE}" \
    --model_name retfound --modality "${MOD}" ${COMMON} \
    --learning_rate 0.001 --backbone_lr_mult 0.15 --llrd_decay 0.85 \
    --drop_path_rate 0.2 --warmup_epochs 5 --amp_bf16 \
    --note "PairedBase_RETFound_${MOD}"
done

# 6. Unified Nested OOF Meta-LR Stacking + Identical 119-Exam Test Evaluation + Cluster Bootstrap
echo ""
echo ">>> [FINAL] Unified Paired Stacking & Held-Out Test Comparison | $(date)"
"${PY}" "${EVAL_ALL}"

echo "========================================================================"
echo "PAIRED BASELINES SUITE COMPLETE: $(date)"
echo "========================================================================"
