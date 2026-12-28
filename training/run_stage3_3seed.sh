#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
TARGET="${1:-all}"   # all | oct0 | oct1 | octa3
SEEDS=(100 2026)     # seed=42 already exists for all 3 locked configs

case "${TARGET}" in
  all)              TOTAL_RUNS=6 ;;  # 2 seeds x 3 modalities
  oct0|oct1|octa3)  TOTAL_RUNS=2 ;;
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
  echo "CMD: ${PYTHON} ${SCRIPT} $*"
  echo "================================================================================"
  "${PYTHON}" "${SCRIPT}" "$@"
}

# Locked unified pipeline across all 3 modalities:
#   FocalBCELoss (gamma=2.0, alpha_pos=0.5 -> [0.5, 0.5]), NoWS,
#   Blur ON (no_blur=False), crop_scale_min=0.85, drop_rate=0.2, WD=0.05, LLRD_FULL

if [[ "${TARGET}" == "all" || "${TARGET}" == "oct0" ]]; then
  for SEED in "${SEEDS[@]}"; do
    run_exp "OCT0 | Stage3 Locked Final (LR=0.0012, WU=0, seed=${SEED})" \
      --model_name "${MODEL}" \
      --modality "OCT0" \
      --master_manifest_csv "${MANIFEST}" \
      --learning_rate "0.0012" \
      --gamma 2 \
      --alpha_pos 0.5 \
      --no_ws \
      --seed "${SEED}" \
      --note "NoWS_S3_OCT0_Final_LR1.2e-3_Seed${SEED}"
  done
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "oct1" ]]; then
  for SEED in "${SEEDS[@]}"; do
    run_exp "OCT1 | Stage3 Locked Final (LR=0.0008, WU=0, seed=${SEED})" \
      --model_name "${MODEL}" \
      --modality "OCT1" \
      --master_manifest_csv "${MANIFEST}" \
      --learning_rate "0.0008" \
      --gamma 2 \
      --alpha_pos 0.5 \
      --no_ws \
      --seed "${SEED}" \
      --note "NoWS_S3_OCT1_Final_LR8e-4_Seed${SEED}"
  done
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "octa3" ]]; then
  for SEED in "${SEEDS[@]}"; do
    run_exp "OCTA3 | Stage3 Locked Final (LR=0.0005, WU=5, seed=${SEED})" \
      --model_name "${MODEL}" \
      --modality "OCTA3" \
      --master_manifest_csv "${MANIFEST}" \
      --learning_rate "0.0005" \
      --gamma 2 \
      --alpha_pos 0.5 \
      --no_ws \
      --warmup_epochs 5 \
      --seed "${SEED}" \
      --note "NoWS_S3_OCTA3_Final_LR5e-4_WU5_Seed${SEED}"
  done
fi

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 3 (${TARGET}) finished (${TOTAL_RUNS} runs)."
