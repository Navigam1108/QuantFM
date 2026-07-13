[CmdletBinding()]
param(
    [string]$Venv = ".venv",

    [string]$Python = "",

    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu130",

    [switch]$Install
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
    throw "Python executable '$Python' was not found. Install Python 3.12 or pass -Python."
}

$PythonVersion = (& $Python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
if ($PythonVersion -ne "3.12") {
    throw "QuantLab requires Python 3.12, but '$Python' is Python $PythonVersion."
}

$VenvPath = Join-Path $ProjectRoot $Venv
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$InstallCommand = "`"$Python`" -m pip install --upgrade torch==2.12.1 torchvision==0.27.1 --index-url $TorchIndexUrl"

if (-not $Install) {
    Write-Host "No changes made. This project currently has a CPU-only PyTorch environment."
    Write-Host "To create a clean CUDA environment, run:"
    Write-Host "  .\scripts\setup_rtx4050_cuda.ps1 -Install"
    Write-Host "It will create '$Venv' and install the pinned PyTorch CUDA 13.0 wheels:"
    Write-Host "  $InstallCommand"
    exit 0
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $VenvPython -m pip install --upgrade "torch==2.12.1" "torchvision==0.27.1" --index-url $TorchIndexUrl
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $VenvPython scripts/train_preflight.py --profile rtx4050 --device cuda:0
exit $LASTEXITCODE

