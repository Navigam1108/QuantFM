#!/usr/bin/env bash
# Submit with: sbatch scripts/train_h100.sbatch --model lightgbm --num-gpus 1
# Override resources at submission time, e.g. sbatch --gpus-per-node=h100:4 ...
#SBATCH --job-name=quantlab-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=quantlab-%x-%j.out

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"

# SLURM_GPUS_ON_NODE is set by Slurm for the default request above. Set NUM_GPUS
# explicitly when a site uses a different variable or GPU binding convention.
export NUM_GPUS="${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}"
export QUANTLAB_PYTHON="${QUANTLAB_PYTHON:-python}"

bash scripts/train_h100.sh --num-gpus "$NUM_GPUS" "$@"

