# One-command deployment (Windows): venv -> dependencies -> checkpoint -> server.
#
#   deploy\start.ps1                         # CPU, port 8077, checkpoint from the hub cache
#   deploy\start.ps1 -Threads 4 -Port 9000   # fewer cores, another port
#   deploy\start.ps1 -ModelDir D:\models\laya-typed-decisions
#
# There is no config file and no service wrapper to install: this script is the deployment.
param(
    [string]$ModelDir = $env:LAYA_MODEL_DIR,
    [int]$Port = 8077,
    [int]$Threads = 0,
    [string]$Device = "cpu",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$venv = Join-Path $root ".venv"
$python = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Host "[deploy] creating venv at $venv"
    python -m venv $venv
}

if (-not $SkipInstall) {
    Write-Host "[deploy] installing dependencies"
    & $python -m pip install --upgrade pip -q
    & $python -m pip install -e $root -q
    & $python -m pip install psutil -q
}

# CPU-only machines: make sure torch is a CPU build rather than failing on a missing CUDA runtime.
$env:CUDA_VISIBLE_DEVICES = if ($Device -eq "cpu") { "-1" } else { "" }
$env:PYTHONUTF8 = "1"
if ($Threads -gt 0) { $env:OMP_NUM_THREADS = "$Threads" }

if (-not $ModelDir) { $ModelDir = "convaiinnovations/laya-typed-decisions" }
Write-Host "[deploy] starting: model=$ModelDir device=$Device port=$Port threads=$Threads"
& $python (Join-Path $root "deploy\serve.py") --model-dir $ModelDir --device $Device --port $Port --threads $Threads
