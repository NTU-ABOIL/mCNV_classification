#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MCNV_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
cd "${ROOT}"

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 1: OOF Meta-Learner Stacking ==="
"${PYTHON}" "${ROOT}/stacking/run_stage3_meta_stacking.py"

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 2: Cluster Bootstrap (single_seed42, B=5000) ==="
"${PYTHON}" "${ROOT}/stacking/cluster_bootstrap_eval.py" \
  --oof_csv "${ROOT}/outputs/meta_stacking_stage3/single_seed42/all_models_oof_predictions.csv" \
  --out_dir "${ROOT}/outputs/meta_stacking_stage3/single_seed42/bootstrap_B5000" \
  --n_boot 5000 --seed 42

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 3: Cluster Bootstrap (ens_3seed, B=5000) ==="
"${PYTHON}" "${ROOT}/stacking/cluster_bootstrap_eval.py" \
  --oof_csv "${ROOT}/outputs/meta_stacking_stage3/ens_3seed/all_models_oof_predictions.csv" \
  --out_dir "${ROOT}/outputs/meta_stacking_stage3/ens_3seed/bootstrap_B5000" \
  --n_boot 5000 --seed 42

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] ALL META STACKING & CLUSTER BOOTSTRAP DONE ==="
