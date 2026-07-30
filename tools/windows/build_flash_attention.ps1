param(
    [string]$FlashAttentionDir,
    [string]$PythonExe,
    [string]$CudaPath,
    [string]$VisualStudioDir,
    [string]$CudaArchs = "120",
    [string]$LocalVersion = "winfull",
    [int]$MaxJobs = 4,
    [int]$NvccThreads = 1,
    [bool]$AllowCudaMismatch = $false,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
if (-not $FlashAttentionDir) {
    $FlashAttentionDir = Join-Path $repoRoot "third_party\flash-attention"
}
if (-not $PythonExe) {
    $PythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
}
if (-not $CudaPath) {
    $CudaPath = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1" }
}

$flashDir = (Resolve-Path $FlashAttentionDir).Path
$python = (Resolve-Path $PythonExe).Path
$cuda = (Resolve-Path $CudaPath).Path
$venvScripts = Split-Path $python -Parent
$patchPath = Join-Path $repoRoot "third_party\patches\flash-attention-windows-build.patch"

$setupPath = Join-Path $flashDir "setup.py"
$setupText = Get-Content -LiteralPath $setupPath -Raw
if ($setupText -notmatch "FLASH_ATTN_ALLOW_CUDA_MISMATCH") {
    if (-not (Test-Path -LiteralPath $patchPath)) {
        throw "Required flash-attn Windows patch was not found at $patchPath"
    }
    git -C $flashDir apply $patchPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply flash-attn Windows patch: $patchPath"
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
} else {
    $vsInstall = $null
}
if (-not $vsInstall -and $VisualStudioDir) {
    $vsInstall = (Resolve-Path -LiteralPath $VisualStudioDir).Path
}
if (-not $vsInstall) {
    throw "Visual Studio Build Tools with MSVC x64 tools was not found. Pass -VisualStudioDir when vswhere cannot locate it."
}

$vcvars = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "vcvars64.bat was not found at $vcvars"
}

if ($Clean) {
    foreach ($name in @("build", "dist", "flash_attn.egg-info")) {
        $target = Join-Path $flashDir $name
        if (Test-Path -LiteralPath $target) {
            $resolved = (Resolve-Path -LiteralPath $target).Path
            if (-not $resolved.StartsWith($flashDir)) {
                throw "Refusing to remove path outside flash-attention: $resolved"
            }
            Remove-Item -LiteralPath $resolved -Recurse -Force
        }
    }
}

$cmdParts = @(
    "set `"PATH=$venvScripts;%PATH%`"",
    "set `"VSLANG=1033`"",
    "call `"$vcvars`"",
    "set `"DISTUTILS_USE_SDK=1`"",
    "set `"MSSdk=1`"",
    "set `"TORCH_DONT_CHECK_COMPILER_ABI=1`"",
    "set `"FLASH_ATTENTION_FORCE_BUILD=TRUE`"",
    "set `"FLASH_ATTN_CUDA_ARCHS=$CudaArchs`"",
    "set `"FLASH_ATTN_LOCAL_VERSION=$LocalVersion`"",
    "set `"MAX_JOBS=$MaxJobs`"",
    "set `"NVCC_THREADS=$NvccThreads`"",
    "set `"CUDA_HOME=$cuda`"",
    "set `"CUDA_PATH=$cuda`""
)
if ($AllowCudaMismatch) {
    $cmdParts += "set `"FLASH_ATTN_ALLOW_CUDA_MISMATCH=1`""
}
$cmdParts += "`"$python`" setup.py bdist_wheel"

Push-Location $flashDir
try {
    cmd.exe /d /s /c ($cmdParts -join " && ")
    if ($LASTEXITCODE -ne 0) {
        throw "flash-attn build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}
