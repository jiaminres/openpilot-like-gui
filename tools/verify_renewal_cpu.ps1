param(
    [string]$Python = "",
    [int]$Threads = 2,
    [string]$ArtifactsDir = ""
)
$ErrorActionPreference = "Stop"
$renewalWorkspace = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = Join-Path $renewalWorkspace '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if ($Threads -lt 1) { throw "Threads must be positive" }
if (-not $ArtifactsDir) {
    $ArtifactsDir = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'GuiPilot\verification'
}
$ArtifactsDir = [IO.Path]::GetFullPath($ArtifactsDir)
New-Item -ItemType Directory -Path $ArtifactsDir -Force | Out-Null
$renewalOldCuda = $env:CUDA_VISIBLE_DEVICES
$renewalOldOmp = $env:OMP_NUM_THREADS
$renewalOldMkl = $env:MKL_NUM_THREADS
$renewalOldLocation = Get-Location
try {
    Set-Location -LiteralPath $renewalWorkspace
    $env:CUDA_VISIBLE_DEVICES = '-1'
    $env:OMP_NUM_THREADS = "$Threads"
    $env:MKL_NUM_THREADS = "$Threads"
    & $Python -m compileall -q guipilot
    if ($LASTEXITCODE -ne 0) { throw "Python compilation failed" }
    & $Python -m ruff check guipilot tools/smoke_renewal_gpu.py tools/download_qwen_model.py tools/download_qwen_modelscope.py
    if ($LASTEXITCODE -ne 0) { throw "Static checks failed" }
    $renewalStamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $renewalTestBase = Join-Path $ArtifactsDir "renewal-cpu-$renewalStamp"
    & $Python -m pytest -o 'addopts=' -q --tb=short `
        "--basetemp=$renewalTestBase" `
        "--junitxml=$renewalTestBase.xml"
    if ($LASTEXITCODE -ne 0) { throw "CPU regression tests failed" }
} finally {
    $env:CUDA_VISIBLE_DEVICES = $renewalOldCuda
    $env:OMP_NUM_THREADS = $renewalOldOmp
    $env:MKL_NUM_THREADS = $renewalOldMkl
    Set-Location -LiteralPath $renewalOldLocation
}
