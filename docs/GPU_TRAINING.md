# GPU training profiles

QuantLab has two explicit GPU launch profiles:

- `scripts/train_rtx4050.ps1` for the local NVIDIA GeForce RTX 4050 Laptop GPU detected on this machine (6,141 MiB reported by `nvidia-smi`).
- `scripts/train_h100.sh` for one or more H100 GPUs, plus `scripts/train_h100.sbatch` for Slurm submission.

Both launchers run `scripts/train_preflight.py` before starting a workload. It validates driver visibility, GPU family, memory floor, number of GPUs, and—outside `--dry-run`—that the selected PyTorch environment can access CUDA. Pass `--allow-different-gpu` only for a deliberately compatible alternative; it retains the memory floor but disables model-name enforcement.

The existing global Python 3.12 environment currently has a CPU-only PyTorch build: the driver sees the RTX 4050 but `torch.cuda.is_available()` is false. The launcher correctly refuses a non-dry run until CUDA PyTorch is installed.

## Local RTX 4050

The RTX 4050 profile reserves memory headroom for Windows and sets PyTorch expandable allocation. It is intended for data/feature work, unit tests, small conventional-model searches, TabFM smoke evaluation, and modest context windows—not a large model sweep.

```powershell
# Hardware check and print the eventual command only
.\scripts\train_rtx4050.ps1 -DryRun

# Create .venv and install pinned CUDA-enabled PyTorch, then verify CUDA.
# This is the only command here that changes the local Python environment.
.\scripts\setup_rtx4050_cuda.ps1 -Install

# Once Stage 4/5 supplies a valid dataset and training CLI
.\scripts\train_rtx4050.ps1 -Python .\.venv\Scripts\python.exe -Model tabfm -Config configs\training\rtx4050.yaml
```

The setup script defaults to PyTorch 2.12.1 and CUDA 13.0 wheels (`cu130`), which the official PyTorch installation matrix currently publishes for Linux and Windows. It creates an isolated `.venv` rather than replacing the existing global CPU build. The PowerShell launcher locates Python 3.12 through `py -3.12` by default; use `-Python` to select the virtual environment.

## H100

Use BF16 on H100. The shell launcher defaults to one GPU because not every QuantLab adapter will be distributed-data-parallel capable. For an adapter that explicitly supports DDP, use multiple visible GPUs:

```bash
# One H100
bash scripts/train_h100.sh --model tabfm --config configs/training/h100.yaml

# An adapter with verified DDP support only
bash scripts/train_h100.sh --model xgboost --num-gpus 4 --config configs/training/h100.yaml

# Slurm: resource flags here override the defaults in the script
sbatch --gpus-per-node=h100:4 scripts/train_h100.sbatch --model xgboost
```

For TabFM, “training” is shorthand for a model run: the released model is a zero-shot in-context predictor, so `fit()` prepares historical context rather than updating weights. Prefer independent fold/model jobs over multi-GPU DDP for TabFM unless a validated adapter later documents distributed support. TabFM context selection, checkpoint revision, backend, precision, device, row cap, and latency are required MLflow metadata.

## Before a real run

1. Complete Stages 1–5 and replace the two `REPLACE_*` values in the chosen config with immutable dataset/split artifacts.
2. Install a CUDA-enabled PyTorch build compatible with the CUDA driver in the selected Python 3.12 environment, then install the model dependencies.
3. Run `--dry-run`, then a tiny, deterministic fold. Record peak GPU memory and latency before increasing the TabFM context cap or trial concurrency.
4. Keep the TabFM run non-commercial unless its published model license permits the intended use. Do not use the launchers to create or submit live orders.

## TabFM CUDA smoke check

Before a multi-fold run, verify that the released model loads on the selected GPU and record the result:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
.\.venv\Scripts\python.exe scripts\tabfm_gpu_smoke.py --device cuda:0 --output artifacts\tabfm-gpu-smoke.json
```

This uses synthetic rows and one estimator; it checks model retrieval, device placement, prediction, timing, and peak CUDA allocation. It is not a model-performance or alpha result.

## Launcher contract

The current launchers target the implemented command below:

```text
python -m quantlab.cli train --config <resolved-config> --model <model> ...
```

The supplied hardware YAML files still contain placeholder dataset-manifest paths, so a non-dry run must stop until the data/dataset commands create an immutable manifest. This is intentional: a GPU script must not silently train against unversioned market data. The initial CLI supports baseline adapters immediately; TabFM additionally requires `pip install -e ".[tabfm]"` in the selected CUDA Python environment.
