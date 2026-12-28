#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
TARGET="${1:-all}"   # all | oct0 | oct1 | octa3

case "${TARGET}" in
  all)   TOTAL_RUNS=12 ;;
  oct0|oct1|octa3) TOTAL_RUNS=4 ;;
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

# Already finished in Step A / Phase 2 (not repeated here):
#   OCT0 : PureBCE+NoWS @ 5e-4 (0.9023), Focal1(a=0.7)+NoWS @ 5e-4 (0.9059)
#   OCT1 : PureBCE+NoWS @ 3e-4 (0.8611, PR=0.6311, BCE=0.2592), Focal1(a=0.7)+NoWS @ 3e-4 (0.8687)
#   OCTA3: PureBCE+NoWS @ 3e-4 (0.7900, PR=0.4244, BCE=0.3174), Focal1(a=0.7)+NoWS @ 3e-4 (0.7858)

# ------------------------------------------------------------------
# OCT0 (4 runs): Isolate Focal2+NoWS @ high LR, lower PureBCE LR, 3:1 WeightedBCE
# ------------------------------------------------------------------
if [[ "${TARGET}" == "all" || "${TARGET}" == "oct0" ]]; then
  run_exp "OCT0 | PureBCE + NoWS | LR=2e-4 (lower bracket)" \
    --model_name "${MODEL}" --modality "OCT0" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "2e-4" --note "NoWS_S1_OCT0_Abl_PureBCE_LR2e-4" \
    --gamma 0.0 --alpha_pos 1.0 --no_ws

  run_exp "OCT0 | Focal2(a=0.5) + NoWS | LR=8e-4 (vs. Focal2+WS 0.9345)" \
    --model_name "${MODEL}" --modality "OCT0" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "8e-4" --note "NoWS_S1_OCT0_Abl_Focal2_A0.5_LR8e-4" \
    --gamma 2.0 --alpha_pos 0.5 --no_ws

  run_exp "OCT0 | Focal2(a=0.5) + NoWS | LR=1.2e-3 (upper LLRD check)" \
    --model_name "${MODEL}" --modality "OCT0" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "1.2e-3" --note "NoWS_S1_OCT0_Abl_Focal2_A0.5_LR1.2e-3" \
    --gamma 2.0 --alpha_pos 0.5 --no_ws

  run_exp "OCT0 | WeightedBCE(a=0.75, 3:1) + NoWS | LR=5e-4" \
    --model_name "${MODEL}" --modality "OCT0" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "5e-4" --note "NoWS_S1_OCT0_Abl_WBCE_A0.75_LR5e-4" \
    --gamma 0.0 --alpha_pos 0.75 --no_ws
fi

# ------------------------------------------------------------------
# OCT1 (4 runs): Isolate Focal2+NoWS @ 5e-4/8e-4, lower PureBCE LR, 3:1 WeightedBCE
# ------------------------------------------------------------------
if [[ "${TARGET}" == "all" || "${TARGET}" == "oct1" ]]; then
  run_exp "OCT1 | PureBCE + NoWS | LR=1.5e-4 (lower bracket)" \
    --model_name "${MODEL}" --modality "OCT1" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "1.5e-4" --note "NoWS_S1_OCT1_Abl_PureBCE_LR1.5e-4" \
    --gamma 0.0 --alpha_pos 1.0 --no_ws

  run_exp "OCT1 | Focal2(a=0.5) + NoWS | LR=5e-4 (vs. Focal2+WS 0.8721)" \
    --model_name "${MODEL}" --modality "OCT1" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "5e-4" --note "NoWS_S1_OCT1_Abl_Focal2_A0.5_LR5e-4" \
    --gamma 2.0 --alpha_pos 0.5 --no_ws

  run_exp "OCT1 | Focal2(a=0.5) + NoWS | LR=8e-4 (LLRD jump check)" \
    --model_name "${MODEL}" --modality "OCT1" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "8e-4" --note "NoWS_S1_OCT1_Abl_Focal2_A0.5_LR8e-4" \
    --gamma 2.0 --alpha_pos 0.5 --no_ws

  run_exp "OCT1 | WeightedBCE(a=0.75, 3:1) + NoWS | LR=3e-4" \
    --model_name "${MODEL}" --modality "OCT1" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "3e-4" --note "NoWS_S1_OCT1_Abl_WBCE_A0.75_LR3e-4" \
    --gamma 0.0 --alpha_pos 0.75 --no_ws
fi

# ------------------------------------------------------------------
# OCTA3 (4 runs): Lower PureBCE LRs, Focal2+NoWS isolate, 3:1 WeightedBCE
# ------------------------------------------------------------------
if [[ "${TARGET}" == "all" || "${TARGET}" == "octa3" ]]; then
  run_exp "OCTA3 | PureBCE + NoWS | LR=1e-4" \
    --model_name "${MODEL}" --modality "OCTA3" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "1e-4" --note "NoWS_S1_OCTA3_Abl_PureBCE_LR1e-4" \
    --gamma 0.0 --alpha_pos 1.0 --no_ws

  run_exp "OCTA3 | PureBCE + NoWS | LR=2e-4" \
    --model_name "${MODEL}" --modality "OCTA3" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "2e-4" --note "NoWS_S1_OCTA3_Abl_PureBCE_LR2e-4" \
    --gamma 0.0 --alpha_pos 1.0 --no_ws

  run_exp "OCTA3 | Focal2(a=0.5) + NoWS | LR=3e-4 (vs. Focal2+WS 0.7789)" \
    --model_name "${MODEL}" --modality "OCTA3" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "3e-4" --note "NoWS_S1_OCTA3_Abl_Focal2_A0.5_LR3e-4" \
    --gamma 2.0 --alpha_pos 0.5 --no_ws

  run_exp "OCTA3 | WeightedBCE(a=0.75, 3:1) + NoWS | LR=3e-4" \
    --model_name "${MODEL}" --modality "OCTA3" --master_manifest_csv "${MANIFEST}" \
    --learning_rate "3e-4" --note "NoWS_S1_OCTA3_Abl_WBCE_A0.75_LR3e-4" \
    --gamma 0.0 --alpha_pos 0.75 --no_ws
fi

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] NoWS Stage 1 (${TARGET}) finished (${TOTAL_RUNS} runs)."
