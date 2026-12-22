#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"

# Fixed anchor LRs for Step A loss comparison (Step B will re-bracket LR around the winning loss)
# Pure BCE removes the 0.5 * (1 - p_t)^2 loss attenuation, so 5e-4 is a safer anchor for OCT0 than 8e-4.
LR_OCT0="5e-4"
LR_OCT1="3e-4"
LR_OCTA3="3e-4"

TOTAL_RUNS=4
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
# 1. OCT0: PureBCE + NoWS vs. Mild Focal (gamma=1.0, alpha=[0.3, 0.7]) + NoWS
# ------------------------------------------------------------------
run_exp "OCT0 | StepA: PureBCE + NoWS (LR=${LR_OCT0})" \
  --model_name "${MODEL}" \
  --modality "OCT0" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "${LR_OCT0}" \
  --note "StepA_OCT0_Abl_PureBCE_NoWS" \
  --gamma 0.0 \
  --alpha_pos 1.0 \
  --no_ws

run_exp "OCT0 | StepA: Focal1(a=0.7) + NoWS (LR=${LR_OCT0})" \
  --model_name "${MODEL}" \
  --modality "OCT0" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "${LR_OCT0}" \
  --note "StepA_OCT0_Abl_Focal1_A0.7_NoWS" \
  --gamma 1.0 \
  --alpha_pos 0.7 \
  --no_ws

# ------------------------------------------------------------------
# 2. OCT1: PureBCE + NoWS vs. Mild Focal (gamma=1.0, alpha=[0.3, 0.7]) + NoWS
# ------------------------------------------------------------------
run_exp "OCT1 | StepA: PureBCE + NoWS (LR=${LR_OCT1})" \
  --model_name "${MODEL}" \
  --modality "OCT1" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "${LR_OCT1}" \
  --note "StepA_OCT1_Abl_PureBCE_NoWS" \
  --gamma 0.0 \
  --alpha_pos 1.0 \
  --no_ws

run_exp "OCT1 | StepA: Focal1(a=0.7) + NoWS (LR=${LR_OCT1})" \
  --model_name "${MODEL}" \
  --modality "OCT1" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "${LR_OCT1}" \
  --note "StepA_OCT1_Abl_Focal1_A0.7_NoWS" \
  --gamma 1.0 \
  --alpha_pos 0.7 \
  --no_ws

# ------------------------------------------------------------------
# 3. OCTA3: Already completed in Phase 2 at LR=3e-4 (PureBCE_NoWS won: 0.7900 vs 0.7858).
#    Uncomment below (and set TOTAL_RUNS=6) only if you want to rerun after code edits.
# ------------------------------------------------------------------
# run_exp "OCTA3 | StepA: PureBCE + NoWS (LR=${LR_OCTA3})" \
#   --model_name "${MODEL}" \
#   --modality "OCTA3" \
#   --master_manifest_csv "${MANIFEST}" \
#   --learning_rate "${LR_OCTA3}" \
#   --note "StepA_OCTA3_Abl_PureBCE_NoWS" \
#   --gamma 0.0 \
#   --alpha_pos 1.0 \
#   --no_ws
#
# run_exp "OCTA3 | StepA: Focal1(a=0.7) + NoWS (LR=${LR_OCTA3})" \
#   --model_name "${MODEL}" \
#   --modality "OCTA3" \
#   --master_manifest_csv "${MANIFEST}" \
#   --learning_rate "${LR_OCTA3}" \
#   --note "StepA_OCTA3_Abl_Focal1_A0.7_NoWS" \
#   --gamma 1.0 \
#   --alpha_pos 0.7 \
#   --no_ws

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All ${TOTAL_RUNS} Step A runs completed."