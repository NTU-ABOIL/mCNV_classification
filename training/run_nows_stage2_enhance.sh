#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
TARGET="${1:-all}"   # all | oct0 | oct1 | octa3

# Stage 1 NoWS winners
OCT0_LR="0.0012";  OCT0_G="2"; OCT0_A="0.5"
OCT1_LR="0.0008";  OCT1_G="2"; OCT1_A="0.5"
OCTA3_LR="0.0003"; OCTA3_G="0"; OCTA3_A="1"

case "${TARGET}" in
  all)        TOTAL_RUNS=12 ;;  # 5 OCT0 + 5 OCT1 + 2 OCTA3
  oct0|oct1)  TOTAL_RUNS=5 ;;
  octa3)      TOTAL_RUNS=2 ;;
  *) echo "Usage: $0 [all|oct0|oct1|octa3]"; exit 1 ;;
esac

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

run_bscan_stage2() {
  local mod="$1" lr="$2" g="$3" a="$4"
  local base=(
    --model_name "${MODEL}"
    --modality "${mod}"
    --master_manifest_csv "${MANIFEST}"
    --learning_rate "${lr}"
    --gamma "${g}"
    --alpha_pos "${a}"
    --no_ws
  )

  # 1. Warmup: stabilize early AdamW steps
  run_exp "${mod} | Stage2 #1: warmup_epochs=5" \
    "${base[@]}" --warmup_epochs 5 \
    --note "NoWS_S2_${mod}_Abl_Warmup5"

  # 2. Effective BS=32 via grad_accum=2: fewer zero-positive batches under NoWS
  run_exp "${mod} | Stage2 #2: grad_accum=2 (eff BS=32)" \
    "${base[@]}" --grad_accum 2 \
    --note "NoWS_S2_${mod}_Abl_GradAccum2"

  # 3. Preserve fine B-scan structures
  run_exp "${mod} | Stage2 #3: no_blur + crop_scale_min=0.92" \
    "${base[@]}" --no_blur --crop_scale_min 0.92 \
    --note "NoWS_S2_${mod}_Abl_NoBlur_Crp092"

  # 4. Label smoothing: curb overconfident logit drift
  run_exp "${mod} | Stage2 #4: label_smoothing=0.05" \
    "${base[@]}" --label_smoothing 0.05 \
    --note "NoWS_S2_${mod}_Abl_LS005"

  # 5. Lower WD + exclude Swin pos_embed / rel_pos_bias_table from WD
  run_exp "${mod} | Stage2 #5: weight_decay=0.02 + swin_no_wd_pos" \
    "${base[@]}" --weight_decay 0.02 --swin_no_wd_pos \
    --note "NoWS_S2_${mod}_Abl_WD002_NoPosWD"
}

if [[ "${TARGET}" == "all" || "${TARGET}" == "oct0" ]]; then
  run_bscan_stage2 "OCT0" "${OCT0_LR}" "${OCT0_G}" "${OCT0_A}"
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "oct1" ]]; then
  run_bscan_stage2 "OCT1" "${OCT1_LR}" "${OCT1_G}" "${OCT1_A}"
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "octa3" ]]; then
  OCTA3_BASE=(
    --model_name "${MODEL}"
    --modality "OCTA3"
    --master_manifest_csv "${MANIFEST}"
    --learning_rate "${OCTA3_LR}"
    --gamma "${OCTA3_G}"
    --alpha_pos "${OCTA3_A}"
    --no_ws
  )

  # Targeted OCTA3 checks (skips NoBlur/WD002 which hurt in anti-overfit probes)
  run_exp "OCTA3 | Stage2 #1: warmup_epochs=5" \
    "${OCTA3_BASE[@]}" --warmup_epochs 5 \
    --note "NoWS_S2_OCTA3_Abl_Warmup5"

  run_exp "OCTA3 | Stage2 #2: grad_accum=2 (eff BS=32)" \
    "${OCTA3_BASE[@]}" --grad_accum 2 \
    --note "NoWS_S2_OCTA3_Abl_GradAccum2"
fi

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] NoWS Stage 2 (${TARGET}) finished (${TOTAL_RUNS} runs)."
