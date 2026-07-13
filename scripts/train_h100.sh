#!/usr/bin/env bash
# Launch a QuantLab workload on one or more H100 GPUs. Run with Bash or submit
# through scripts/train_h100.sbatch on a Slurm cluster.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${QUANTLAB_PYTHON:-python}"
CONFIG="configs/training/h100.yaml"
MODEL="tabfm"
NUM_GPUS="${NUM_GPUS:-1}"
DRY_RUN=0
ALLOW_DIFFERENT_GPU=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash scripts/train_h100.sh [options] [-- extra QuantLab CLI options]

Options:
  --config PATH              Training config (default: configs/training/h100.yaml)
  --model NAME               tabfm, lightgbm, catboost, xgboost, random_forest, or logistic_regression
  --num-gpus N               Number of visible H100 GPUs to use (default: 1)
  --python PATH              Python interpreter (default: $QUANTLAB_PYTHON or python)
  --allow-different-gpu      Enforce memory only; useful for compatible newer GPUs
  --dry-run                  Check hardware and print the command without importing PyTorch or training
  -h, --help                 Show this message
EOF
}

while (($#)); do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --num-gpus) NUM_GPUS="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --allow-different-gpu) ALLOW_DIFFERENT_GPU=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if ! [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--num-gpus must be a positive integer." >&2
  exit 2
fi
case "$MODEL" in
  tabfm|lightgbm|catboost|xgboost|random_forest|logistic_regression) ;;
  *) echo "Unsupported model '$MODEL'." >&2; exit 2 ;;
esac

cd "$PROJECT_ROOT"
if [[ "$CONFIG" != /* ]]; then CONFIG="$PROJECT_ROOT/$CONFIG"; fi
if [[ ! -f "$CONFIG" ]]; then
  echo "Training config not found: $CONFIG" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NCCL_ASYNC_ERROR_HANDLING="1"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

PREFLIGHT=(scripts/train_preflight.py --profile h100 --device cuda --min-gpus "$NUM_GPUS")
if (( ALLOW_DIFFERENT_GPU )); then PREFLIGHT+=(--allow-different-gpu); fi
if (( DRY_RUN )); then PREFLIGHT+=(--skip-torch); fi
"$PYTHON_BIN" "${PREFLIGHT[@]}"

TRAIN_ARGS=(
  -m quantlab.cli train
  --config "$CONFIG"
  --model "$MODEL"
  --device cuda
  --precision bf16
  --strategy "$([[ "$NUM_GPUS" == "1" ]] && echo single_gpu || echo ddp)"
  --profile h100
  "${EXTRA_ARGS[@]}"
)

if (( DRY_RUN )); then
  printf 'Preflight passed. Training command (not executed):\n%s' "$PYTHON_BIN"
  printf ' %q' "${TRAIN_ARGS[@]}"
  printf '\n'
  exit 0
fi

if [[ "$NUM_GPUS" == "1" ]]; then
  exec "$PYTHON_BIN" "${TRAIN_ARGS[@]}"
fi

# Multi-GPU execution is only valid for a future adapter that declares DDP
# support. TabFM is zero-shot/context inference and should normally use one GPU
# per run; parallelise independent folds instead of assuming DDP helps it.
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" "${TRAIN_ARGS[@]}"

