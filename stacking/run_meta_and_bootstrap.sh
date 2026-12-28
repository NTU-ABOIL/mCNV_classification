#!/usr/bin/env bash
set -euo pipefail

cd /srv/mCNV_ML/Swin_Meta
PYTHON="/srv/mCNV_ML/Swin_Meta/.venv_Swin/bin/python"

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 1: OOF Meta-Learner Stacking ==="
"${PYTHON}" /srv/mCNV_ML/Swin_Meta/stacking/run_stage3_meta_stacking.py

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 2: Cluster Bootstrap (single_seed42, B=5000) ==="
"${PYTHON}" /srv/mCNV_ML/Swin_Meta/stacking/cluster_bootstrap_eval.py \
  --oof_csv /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/single_seed42/all_models_oof_predictions.csv \
  --out_dir /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/single_seed42/bootstrap_B5000 \
  --n_boot 5000 --seed 42

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Step 3: Cluster Bootstrap (ens_3seed, B=5000) ==="
"${PYTHON}" /srv/mCNV_ML/Swin_Meta/stacking/cluster_bootstrap_eval.py \
  --oof_csv /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/ens_3seed/all_models_oof_predictions.csv \
  --out_dir /srv/mCNV_ML/Swin_Meta/outputs/meta_stacking_stage3/ens_3seed/bootstrap_B5000 \
  --n_boot 5000 --seed 42

echo ""
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] ALL META STACKING & CLUSTER BOOTSTRAP DONE ==="
