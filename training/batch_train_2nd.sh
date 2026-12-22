#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
TOTAL_RUNS=7
CUR_RUN=0

run_exp() {
  CUR_RUN=$((CUR_RUN + 1))
  local desc="$1"
  shift
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] (${CUR_RUN}/${TOTAL_RUNS}) ${desc}"
  echo "CMD: python ${SCRIPT} $*"
  echo "================================================================================"
  python "${SCRIPT}" "$@"
}

# ------------------------------------------------------------------
# 1. OCT0: Upward LR bracket above 3e-4 (default focal + WS)
# ------------------------------------------------------------------
for LR in "5e-4" "8e-4"; do
  run_exp "OCT0 | LR=${LR}" \
    --model_name "${MODEL}" \
    --modality "OCT0" \
    --master_manifest_csv "${MANIFEST}" \
    --learning_rate "${LR}" \
    --note "Phase2_lr_bracket"
done

# ------------------------------------------------------------------
# 2. OCT1: Tight LR bracket around 3e-4 (default focal + WS)
# ------------------------------------------------------------------
for LR in "2e-4" "5e-4"; do
  run_exp "OCT1 | LR=${LR}" \
    --model_name "${MODEL}" \
    --modality "OCT1" \
    --master_manifest_csv "${MANIFEST}" \
    --learning_rate "${LR}" \
    --note "Phase2_lr_bracket"
done

# ------------------------------------------------------------------
# 3. OCTA3: Loss & sampler ablation at LR=3e-4
# ------------------------------------------------------------------
# Run A: Pure BCE (natural prior, no oversampling) -> FL1_1_0_WSoff
run_exp "OCTA3 | Ablation A: Pure BCE, No WS" \
  --model_name "${MODEL}" \
  --modality "OCTA3" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "3e-4" \
  --note "Phase2_OCTA3_Abl_PureBCE_NoWS" \
  --gamma 0.0 \
  --alpha_pos 1.0 \
  --no_ws

# Run B: Pure BCE + mild weighted sampler -> FL1_1_0_WSon_1_1.5
run_exp "OCTA3 | Ablation B: Pure BCE, WS pos=1.5" \
  --model_name "${MODEL}" \
  --modality "OCTA3" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "3e-4" \
  --note "Phase2_OCTA3_Abl_PureBCE_WS1.5" \
  --gamma 0.0 \
  --alpha_pos 1.0 \
  --ws_pos 1.5

# Run C: Soft focal (gamma=1.0, alpha=[0.3, 0.7]), no WS -> FL0.3_0.7_1_WSoff
run_exp "OCTA3 | Ablation C: Soft Focal (gamma=1.0, alpha_pos=0.7), No WS" \
  --model_name "${MODEL}" \
  --modality "OCTA3" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "3e-4" \
  --note "Phase2_OCTA3_Abl_Focal1_A0.7_NoWS" \
  --gamma 1.0 \
  --alpha_pos 0.7 \
  --no_ws

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All ${TOTAL_RUNS} Phase 2 runs completed."