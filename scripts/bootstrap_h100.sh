#!/usr/bin/env bash
# Bootstrap an isolated H100 research environment after the source archive has
# been extracted on the remote machine. It never transfers secrets or data.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
INSTALL_TABFM=1

if [[ "${1:-}" == "--without-tabfm" ]]; then
  INSTALL_TABFM=0
fi

cd "$PROJECT_ROOT"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.12 was not found. Set PYTHON_BIN to a Python 3.12 executable." >&2
  exit 2
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
PYTHON="$(pwd)/.venv/bin/python"
"$PYTHON" -m pip install --upgrade pip

# Pin the same CUDA wheel used by the local RTX profile. If the remote driver's
# CUDA compatibility rejects it, choose a compatible wheel before proceeding.
"$PYTHON" -m pip install --upgrade \
  torch==2.12.1 torchvision==0.27.1 \
  --index-url https://download.pytorch.org/whl/cu130
"$PYTHON" -m pip install --editable ".[dev,gbdt]"
if (( INSTALL_TABFM )); then
  "$PYTHON" -m pip install --editable ".[tabfm]"
fi

mkdir -p artifacts
"$PYTHON" scripts/train_preflight.py --profile h100 --device cuda
"$PYTHON" -m pytest
"$PYTHON" -m ruff check .
"$PYTHON" -m pip freeze | sort > artifacts/h100-pip-freeze.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  > artifacts/h100-gpu.txt

echo "Bootstrap complete. Saved environment evidence under artifacts/."

