#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MCNV_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
cd "${SCRIPT_DIR}"
SCRIPT="Swin_train_singlemode_oof.py"
MANIFEST="../outputs/manifests/master_split/master_manifest_paired_5fold.csv"
MODEL="swin_tiny"
MOD="OCTA3"
NOTE="NoWS_S2_OCTA3_Abl_GradAccum2"

echo "=== Cleaning old/empty ${NOTE}_* folders ==="
find \
  "${ROOT}/checkpoints/${MODEL}/${MOD}" \
  "${ROOT}/outputs/training/${MODEL}/${MOD}" \
  "${ROOT}/outputs/oof_predictions/${MODEL}/${MOD}" \
  -maxdepth 1 -type d -name "${NOTE}_*" -print -exec rm -rf {} +

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Rerunning ${NOTE} ==="
"${PYTHON}" "${SCRIPT}" \
  --model_name "${MODEL}" \
  --modality "${MOD}" \
  --master_manifest_csv "${MANIFEST}" \
  --learning_rate "0.0003" \
  --gamma "0" \
  --alpha_pos "1" \
  --no_ws \
  --grad_accum 2 \
  --note "${NOTE}"

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Done: ${NOTE} ==="
