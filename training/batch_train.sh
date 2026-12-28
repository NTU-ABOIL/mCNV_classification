#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
NOTE="Phase1_log_grid_search"

MODALITIES=(
  "OCT1"
)

LRS=(
  "1e-5"
  "3e-5"
  "1e-4"
  "3e-4"
)

for MOD in "${MODALITIES[@]}"; do
  for LR in "${LRS[@]}"; do
    echo "=================================================================="
    echo "[START] Model=${MODEL} | Modality=${MOD} | LR=${LR} | Note=${NOTE}"
    echo "=================================================================="

    python "${SCRIPT}" \
      --model_name "${MODEL}" \
      --modality "${MOD}" \
      --master_manifest_csv "${MANIFEST}" \
      --note "${NOTE}" \
      --learning_rate "${LR}"

    echo "[DONE]  Modality=${MOD} | LR=${LR}"
  done
done