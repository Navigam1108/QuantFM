[CmdletBinding()]
param(
    [ValidateSet("tabfm", "lightgbm", "catboost", "xgboost", "random_forest", "logistic_regression")]
    [string]$Model = "tabfm",

    [string]$Config = "configs/training/rtx4050.yaml",

    [string]$Python = "",

    [switch]$AllowDifferentGpu,

    [switch]$DryRun,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

if ([string]::IsNullOrWhiteSpace($Python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $Python = (& py -3.12 -c "import sys; print(sys.executable)").Trim()
    }
    else {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python executable '$Python' was not found. Pass -Python with a Python 3.12 environment."
}

$ConfigPath = (Resolve-Path -LiteralPath (Join-Path $ProjectRoot $Config)).Path

# The verified local GPU is an RTX 4050 Laptop GPU with approximately 6 GiB VRAM.
# Keep fragmentation low and leave headroom for Windows/display allocations.
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True,max_split_size_mb:64"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = if ($env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS } else { "4" }
$env:MKL_NUM_THREADS = if ($env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS } else { "4" }

$PreflightArgs = @("scripts/train_preflight.py", "--profile", "rtx4050", "--device", "cuda:0")
if ($AllowDifferentGpu) { $PreflightArgs += "--allow-different-gpu" }
if ($DryRun) { $PreflightArgs += "--skip-torch" }
& $Python @PreflightArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$TrainArgs = @(
    "-m", "quantlab.cli", "train",
    "--config", $ConfigPath,
    "--model", $Model,
    "--device", "cuda:0",
    "--precision", "fp16",
    "--strategy", "single_gpu",
    "--profile", "rtx4050"
) + $ExtraArgs

if ($DryRun) {
    Write-Host "Preflight passed. Training command (not executed):"
    Write-Host "$Python $($TrainArgs -join ' ')"
    exit 0
}

& $Python @TrainArgs
exit $LASTEXITCODE

