# One-command deployment (Windows): venv -> dependencies -> checkpoint -> server.
#
#   deploy\start.ps1                         # CPU, port 8077, checkpoint from the hub cache
#   deploy\start.ps1 -Threads 4 -Port 9000   # fewer cores, another port
#   deploy\start.ps1 -ModelDir D:\models\laya-typed-decisions
#   deploy\start.ps1 -Provider cloud         # Aliyun/Qianwen decision-model, no checkpoint
#   deploy\start.ps1 -Provider cloud -CloudWorkspace ws-... -CloudRegion cn-beijing
#
# There is no config file and no service wrapper to install: this script is the deployment.
param(
    [string]$ModelDir = $env:LAYA_MODEL_DIR,
    [int]$Port = 8077,
    [int]$Threads = 0,
    [string]$Device = "cpu",
    [ValidateSet("local", "cloud", "both")]
    [string]$Provider = $(if ($env:LAYA_PROVIDER) { $env:LAYA_PROVIDER } else { "local" }),
    [string]$CloudApiKey = $env:LAYA_CLOUD_API_KEY,
    [string]$CloudBaseUrl = $env:LAYA_CLOUD_BASE_URL,
    [string]$CloudWorkspace = $env:LAYA_CLOUD_WORKSPACE,
    [string]$CloudRegion = $env:LAYA_CLOUD_REGION,
    [string]$CloudModel = $env:LAYA_CLOUD_MODEL,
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
    if ($Provider -eq "cloud") {
        Write-Host "[deploy] cloud-only: skipping torch/laya install"
    } else {
        Write-Host "[deploy] installing dependencies"
        & $python -m pip install --upgrade pip -q
        & $python -m pip install -e $root -q
        & $python -m pip install psutil -q
    }
}

# CPU-only machines: make sure torch is a CPU build rather than failing on a missing CUDA runtime.
$env:CUDA_VISIBLE_DEVICES = if ($Device -eq "cpu") { "-1" } else { "" }
$env:PYTHONUTF8 = "1"
if ($Threads -gt 0) { $env:OMP_NUM_THREADS = "$Threads" }

if (-not $ModelDir) { $ModelDir = "convaiinnovations/laya-typed-decisions" }
if ($CloudApiKey) { $env:LAYA_CLOUD_API_KEY = $CloudApiKey }
if ($CloudBaseUrl) { $env:LAYA_CLOUD_BASE_URL = $CloudBaseUrl }
if ($CloudWorkspace) { $env:LAYA_CLOUD_WORKSPACE = $CloudWorkspace }
if ($CloudRegion) { $env:LAYA_CLOUD_REGION = $CloudRegion }
if ($CloudModel) { $env:LAYA_CLOUD_MODEL = $CloudModel }

$serveArgs = @(
    (Join-Path $root "deploy\serve.py"),
    "--provider", $Provider,
    "--model-dir", $ModelDir,
    "--device", $Device,
    "--port", "$Port",
    "--threads", "$Threads"
)
Write-Host "[deploy] starting: provider=$Provider model=$ModelDir device=$Device port=$Port threads=$Threads"
& $python @serveArgs
