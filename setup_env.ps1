# 一键为 RTX 5070 Ti (Blackwell / CUDA 12.8+) 创建独立 .venv 并安装 PyTorch
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
}

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$pip = Join-Path $PSScriptRoot ".venv\Scripts\pip.exe"

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $py -m pip install --upgrade pip

Write-Host "Installing PyTorch (CUDA 12.8 for RTX 5070 Ti)..." -ForegroundColor Cyan
& $pip install torch --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing project dependencies..." -ForegroundColor Cyan
& $pip install -r requirements.txt

Write-Host "Verifying CUDA availability..." -ForegroundColor Green
& $py -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
