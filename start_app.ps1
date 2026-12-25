<#
.SYNOPSIS
Launch OceanEmbed STERIC-JEPA (FastAPI backend + Next.js scientific dashboard).
#>
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [switch]$Prod
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$PyExe = Join-Path $Root ".venv\Scripts\python.exe"
$WebDir = Join-Path $Root "web"

if (-not (Test-Path $PyExe)) {
    throw "Virtual environment not found at $PyExe. Run setup instructions in README.md first."
}

if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "2" }
if (-not $env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS = "2" }
$env:STERIC_API_URL = "http://127.0.0.1:$ApiPort"

Write-Host "Starting STERIC-JEPA FastAPI server on http://127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath $PyExe `
    -ArgumentList "-m", "uvicorn", "steric_jepa.api.server:app", "--host", "127.0.0.1", "--port", "$ApiPort" `
    -WorkingDirectory $Root `
    -NoNewWindow `
    -PassThru

try {
    $healthUrl = "http://127.0.0.1:$ApiPort/health"
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        if ($apiProc.HasExited) {
            throw "FastAPI server exited unexpectedly with code $($apiProc.ExitCode)."
        }
        try {
            $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
            if ($resp.status -eq "ok") {
                Write-Host "FastAPI ready (mode: $($resp.mode), domain: $($resp.domain))." -ForegroundColor Green
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    if (-not $ready) {
        throw "Timed out waiting for FastAPI /health endpoint."
    }

    Push-Location $WebDir
    if (-not (Test-Path (Join-Path $WebDir "node_modules"))) {
        Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
        npm.cmd install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
    }

    if ($Prod) {
        if (-not (Test-Path (Join-Path $WebDir ".next\BUILD_ID"))) {
            Write-Host "Building Next.js production bundle..." -ForegroundColor Cyan
            npm.cmd run build
            if ($LASTEXITCODE -ne 0) { throw "next build failed." }
        }
        Write-Host "Starting Next.js production server on http://127.0.0.1:$WebPort ..." -ForegroundColor Cyan
        npx.cmd next start -H 127.0.0.1 -p $WebPort
    } else {
        Write-Host "Starting Next.js dev server on http://127.0.0.1:$WebPort ..." -ForegroundColor Cyan
        npx.cmd next dev -H 127.0.0.1 -p $WebPort
    }
} finally {
    if ($null -ne $WebDir -and (Get-Location).Path -eq $WebDir) {
        Pop-Location
    }
    if ($apiProc -and -not $apiProc.HasExited) {
        Write-Host "Stopping FastAPI backend (PID $($apiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
