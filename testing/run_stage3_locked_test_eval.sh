#!/usr/bin/env bash
set -euo pipefail

cd /srv/mCNV_ML/Swin_Meta
/srv/mCNV_ML/Swin_Meta/.venv_Swin/bin/python /srv/mCNV_ML/Swin_Meta/testing/run_stage3_locked_test_eval.py
