#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MCNV_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${MCNV_PYTHON:-/srv/mCNV_ML/shared/envs/.venv_Swin/bin/python}"
cd "${ROOT}"
"${PYTHON}" "${ROOT}/testing/run_stage3_locked_test_eval.py"
