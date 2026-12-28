#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
MOD="OCTA3"
TOTAL_RUNS=3
CUR_RUN=0

BASE=(
  --model_name "${MODEL}"
  --modality "${MOD}"
  --master_manifest_csv "${MANIFEST}"
  --gamma 2
  --alpha_pos 0.5
  --no_ws
)

run_probe() {
  CUR_RUN=$((CUR_RUN + 1))
  local note="$1"
  shift
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] (${CUR_RUN}/${TOTAL_RUNS}) ${note}"
  echo "CMD: ${PYTHON} ${SCRIPT} ${BASE[*]} --note ${note} $*"
  echo "================================================================================"
  "${PYTHON}" "${SCRIPT}" "${BASE[@]}" --note "${note}" "$@"
}

# 1. Focal gamma=2, alpha=0.5, lr=5e-4
run_probe "OCTA3_Probe_Focal2_A0.5_LR5e-4" --learning_rate 0.0005

# 2. Focal gamma=2, alpha=0.5, lr=8e-4
run_probe "OCTA3_Probe_Focal2_A0.5_LR8e-4" --learning_rate 0.0008

# 3. Focal gamma=2, alpha=0.5, lr=5e-4 + warmup_epochs=5
run_probe "OCTA3_Probe_Focal2_A0.5_LR5e-4_Warmup5" --learning_rate 0.0005 --warmup_epochs 5

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All ${TOTAL_RUNS} OCTA3 Focal2 LR probes completed."
