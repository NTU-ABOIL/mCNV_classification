#!/usr/bin/env bash
set -euo pipefail

SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
MOD="OCTA3"
TOTAL_RUNS=5
CUR_RUN=0

BASE=(
  --model_name "${MODEL}"
  --modality "${MOD}"
  --master_manifest_csv "${MANIFEST}"
  --learning_rate "3e-4"
  --gamma 0.0
  --alpha_pos 1.0
  --no_ws
)

run_probe() {
  CUR_RUN=$((CUR_RUN + 1))
  local note="$1"
  shift
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] (${CUR_RUN}/${TOTAL_RUNS}) ${note}"
  echo "CMD: python ${SCRIPT} ${BASE[*]} --note ${note} $*"
  echo "================================================================================"
  python "${SCRIPT}" "${BASE[@]}" --note "${note}" "$@"
}

# 1. Slow down backbone adaptation under LLRD
# run_probe "OCTA3_Probe_LRMul003" --backbone_lr_mult 0.03 --warmup_epochs 5

# # 2. Stochastic depth + head dropout (requires patched Swin_model_factory.py)
# run_probe "OCTA3_Probe_DP02_DR03" --drop_path_rate 0.2 --drop_rate 0.3 --warmup_epochs 5

# # 3. Label smoothing + eff BS=32
# run_probe "OCTA3_Probe_LS01_GA2" --label_smoothing 0.1 --grad_accum 2 --warmup_epochs 5

# 4. Preserve fine OCTA3 vessels + pos-embed no-WD
run_probe "OCTA3_Probe_NoBlur_NoPosWD" --no_blur --crop_scale_min 0.92 --swin_no_wd_pos --weight_decay 0.02

# 5. Combined anti-overfit candidate
run_probe "OCTA3_Probe_Combo_AntiFit" \
  --backbone_lr_mult 0.05 --drop_path_rate 0.1 --label_smoothing 0.05 --grad_accum 2 --warmup_epochs 5

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All ${TOTAL_RUNS} OCTA3 anti-overfit probes completed."
